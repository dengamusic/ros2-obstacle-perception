#include "os_core/box_fit.hpp"

#include <algorithm>
#include <cmath>
#include <limits>

namespace os_core {

Box fit_box(const Cloud& cloud, const std::vector<uint32_t>& indices, const BoxFitParams& params) {
  Box box;
  if (indices.empty()) return box;

  float zmin = std::numeric_limits<float>::max(), zmax = std::numeric_limits<float>::lowest();
  for (uint32_t i : indices) {
    zmin = std::min(zmin, cloud[i].z);
    zmax = std::max(zmax, cloud[i].z);
  }

  constexpr float kPi = 3.14159265359f;
  constexpr float kDeg = kPi / 180.f;
  std::vector<float> c1(indices.size()), c2(indices.size());
  // Closeness score of the rectangle at heading theta: each point counts with 1/distance to its nearer
  // rectangle edge along each axis.
  auto score_at = [&](float theta) {
    const float ct = std::cos(theta), st = std::sin(theta);
    float c1min = std::numeric_limits<float>::max(), c1max = std::numeric_limits<float>::lowest();
    float c2min = c1min, c2max = c1max;
    for (size_t k = 0; k < indices.size(); ++k) {
      const Point& q = cloud[indices[k]];
      c1[k] = ct * q.x + st * q.y;   // along e1 = (cos, sin)
      c2[k] = -st * q.x + ct * q.y;  // along e2 = (-sin, cos)
      c1min = std::min(c1min, c1[k]);
      c1max = std::max(c1max, c1[k]);
      c2min = std::min(c2min, c2[k]);
      c2max = std::max(c2max, c2[k]);
    }
    float score = 0.f;
    for (size_t k = 0; k < indices.size(); ++k) {
      const float d1 = std::min(c1max - c1[k], c1[k] - c1min);
      const float d2 = std::min(c2max - c2[k], c2[k] - c2min);
      score += 1.f / std::max(std::min(d1, d2), params.min_distance);
    }
    return score;
  };
  // Headings are equivalent modulo 90 degrees. Coarse pass over [0, 90), then a fine pass around the best.
  float best_score = -1.f, best_theta = 0.f;
  auto search = [&](float from_deg, float to_deg, float step_deg) {
    const int n = static_cast<int>(std::ceil((to_deg - from_deg) / step_deg - 1e-4f));
    for (int k = 0; k < n; ++k) {
      const float d = from_deg + static_cast<float>(k) * step_deg;
      const float theta = std::fmod(d + 90.f, 90.f) * kDeg;
      const float sc = score_at(theta);
      if (sc > best_score) {
        best_score = sc;
        best_theta = theta;
      }
    }
  };
  const float fine = std::max(params.angle_step_deg, 0.01f);
  if (params.coarse_step_deg <= fine) {
    search(0.f, 90.f, fine);
  } else {
    search(0.f, 90.f, params.coarse_step_deg);
    const float centre = best_theta / kDeg;
    search(centre - params.coarse_step_deg, centre + params.coarse_step_deg + fine, fine);
  }

  const float ct = std::cos(best_theta), st = std::sin(best_theta);
  float c1min = std::numeric_limits<float>::max(), c1max = std::numeric_limits<float>::lowest();
  float c2min = c1min, c2max = c1max;
  for (uint32_t i : indices) {
    const float a = ct * cloud[i].x + st * cloud[i].y, b = -st * cloud[i].x + ct * cloud[i].y;
    c1min = std::min(c1min, a);
    c1max = std::max(c1max, a);
    c2min = std::min(c2min, b);
    c2max = std::max(c2max, b);
  }
  const float m1 = 0.5f * (c1min + c1max), m2 = 0.5f * (c2min + c2max);
  box.cx = ct * m1 - st * m2;
  box.cy = st * m1 + ct * m2;
  box.cz = 0.5f * (zmin + zmax);
  box.height = zmax - zmin;
  const float e1 = c1max - c1min, e2 = c2max - c2min;
  // Report length along the longer side; yaw in (-pi/2, pi/2] (a box has no front from geometry alone).
  if (e1 >= e2) {
    box.length = e1;
    box.width = e2;
    box.yaw = best_theta;
  } else {
    box.length = e2;
    box.width = e1;
    box.yaw = best_theta + kPi / 2.f;
  }
  if (box.yaw > kPi / 2.f) box.yaw -= kPi;
  return box;
}

}  // namespace os_core
