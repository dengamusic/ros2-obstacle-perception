#include "os_core/ground_segmentation.hpp"

#include <Eigen/Dense>
#include <algorithm>
#include <cmath>
#include <numeric>
#include <stdexcept>

namespace os_core {
namespace {

constexpr float kTwoPi = 6.28318530718f;

// Plane n.p + d = 0 with n.z > 0, so n.p + d is the signed height above the plane.
struct Plane {
  Eigen::Vector3f n{0.f, 0.f, 1.f};
  float d = 0.f;
  float dist(const Point& p) const { return n.x() * p.x + n.y() * p.y + n.z() * p.z + d; }
  float height_at(float x, float y) const { return -(n.x() * x + n.y() * y + d) / n.z(); }
};

// Least-squares plane through the given points (smallest-variance direction of their covariance).
// Rejects point sets that are nearly a line (middle eigenvalue < min_planarity x largest): one LiDAR ring
// arc in a far bin fits every plane that contains the arc, and noise picks a tilted one.
bool fit_plane(const Cloud& cloud, const std::vector<uint32_t>& idx, Plane& out, float min_planarity) {
  if (idx.size() < 3) return false;
  Eigen::Vector3f mean = Eigen::Vector3f::Zero();
  for (uint32_t i : idx) mean += Eigen::Vector3f(cloud[i].x, cloud[i].y, cloud[i].z);
  mean /= static_cast<float>(idx.size());
  Eigen::Matrix3f cov = Eigen::Matrix3f::Zero();
  for (uint32_t i : idx) {
    const Eigen::Vector3f q = Eigen::Vector3f(cloud[i].x, cloud[i].y, cloud[i].z) - mean;
    cov += q * q.transpose();
  }
  Eigen::SelfAdjointEigenSolver<Eigen::Matrix3f> solver(cov);
  const Eigen::Vector3f ev = solver.eigenvalues();  // ascending
  if (ev(1) < min_planarity * ev(2)) return false;
  Eigen::Vector3f n = solver.eigenvectors().col(0);
  if (n.z() < 0.f) n = -n;
  if (n.z() < 1e-3f) return false;  // vertical: cannot be ground
  out.n = n;
  out.d = -n.dot(mean);
  return true;
}

}  // namespace

GroundSegmentation::GroundSegmentation(GroundParams params) : params_(std::move(params)) {
  const size_t zones = params_.zone_rings.size();
  if (zones == 0 || params_.zone_edges.size() != zones + 1 || params_.zone_sectors.size() != zones) {
    throw std::invalid_argument("GroundParams: zone_edges must have one more entry than zone_rings/zone_sectors");
  }
  for (size_t z = 0; z < zones; ++z) {
    if (params_.zone_rings[z] <= 0 || params_.zone_sectors[z] <= 0 ||
        params_.zone_edges[z + 1] <= params_.zone_edges[z]) {
      throw std::invalid_argument("GroundParams: zones must be non-empty and increasing");
    }
  }
}

GroundResult GroundSegmentation::segment(const Cloud& cloud) const {
  const GroundParams& p = params_;
  const size_t zones = p.zone_rings.size();

  // Flattened bin index: zone offset + ring * sectors + sector.
  std::vector<size_t> zone_offset(zones + 1, 0);
  for (size_t z = 0; z < zones; ++z) {
    zone_offset[z + 1] = zone_offset[z] + static_cast<size_t>(p.zone_rings[z] * p.zone_sectors[z]);
  }
  std::vector<std::vector<uint32_t>> bins(zone_offset[zones]);

  GroundResult result;
  result.label.assign(cloud.size(), kIgnored);
  result.height.assign(cloud.size(), 0.f);

  const float r_min = std::max(p.min_range, p.zone_edges.front());
  for (uint32_t i = 0; i < cloud.size(); ++i) {
    const Point& q = cloud[i];
    const float r = std::hypot(q.x, q.y);
    if (!std::isfinite(r) || r < r_min || r >= p.zone_edges.back()) continue;
    const size_t z = static_cast<size_t>(std::upper_bound(p.zone_edges.begin(), p.zone_edges.end(), r) -
                                         p.zone_edges.begin()) - 1;
    const float ring_w = (p.zone_edges[z + 1] - p.zone_edges[z]) / static_cast<float>(p.zone_rings[z]);
    const int ring = std::min(p.zone_rings[z] - 1, static_cast<int>((r - p.zone_edges[z]) / ring_w));
    float az = std::atan2(q.y, q.x);
    if (az < 0.f) az += kTwoPi;
    const int sector = std::min(p.zone_sectors[z] - 1, static_cast<int>(az / kTwoPi * static_cast<float>(p.zone_sectors[z])));
    bins[zone_offset[z] + static_cast<size_t>(ring * p.zone_sectors[z] + sector)].push_back(i);
  }

  Plane flat;  // horizontal plane at the nominal sensor height: the reference for the innermost bins
  flat.d = p.sensor_height;
  std::vector<Plane> planes(bins.size(), flat);
  const float min_nz = std::cos(p.max_slope_deg * kTwoPi / 360.f);

  std::vector<uint32_t> seeds, inliers;
  // Zones and rings run outwards so every bin's inner neighbour is already solved.
  for (size_t z = 0; z < zones; ++z) {
    const float ring_w = (p.zone_edges[z + 1] - p.zone_edges[z]) / static_cast<float>(p.zone_rings[z]);
    for (int ring = 0; ring < p.zone_rings[z]; ++ring) {
      for (int s = 0; s < p.zone_sectors[z]; ++s) {
        const size_t b = zone_offset[z] + static_cast<size_t>(ring * p.zone_sectors[z] + s);
        const float az_c = (static_cast<float>(s) + 0.5f) * kTwoPi / static_cast<float>(p.zone_sectors[z]);

        // The inner neighbour: previous ring of this zone, or the last ring of the previous zone at
        // the same azimuth (zones have different sector counts).
        Plane inner = flat;
        if (ring > 0) {
          inner = planes[b - static_cast<size_t>(p.zone_sectors[z])];
        } else if (z > 0) {
          const int ps = std::min(p.zone_sectors[z - 1] - 1,
                                  static_cast<int>(az_c / kTwoPi * static_cast<float>(p.zone_sectors[z - 1])));
          inner = planes[zone_offset[z - 1] +
                         static_cast<size_t>((p.zone_rings[z - 1] - 1) * p.zone_sectors[z - 1] + ps)];
        }

        Plane plane = inner;
        std::vector<uint32_t>& bin = bins[b];
        if (static_cast<int>(bin.size()) >= p.min_points) {
          // Lowest-point representative, ignoring noise far below the expected ground.
          std::sort(bin.begin(), bin.end(), [&](uint32_t a, uint32_t c) { return cloud[a].z < cloud[c].z; });
          size_t first = 0;
          while (first < bin.size() && inner.dist(cloud[bin[first]]) < -1.0f) ++first;
          const size_t n_low = std::min(bin.size() - first, static_cast<size_t>(p.num_lowest));
          if (n_low > 0) {
            float lpr = 0.f;
            for (size_t k = first; k < first + n_low; ++k) lpr += cloud[bin[k]].z;
            lpr /= static_cast<float>(n_low);
            seeds.clear();
            for (size_t k = first; k < bin.size() && cloud[bin[k]].z < lpr + p.seed_threshold; ++k) {
              seeds.push_back(bin[k]);
            }
            Plane fitted;
            bool ok = fit_plane(cloud, seeds, fitted, p.min_planarity);
            for (int it = 1; ok && it < p.iterations; ++it) {
              inliers.clear();
              for (uint32_t i : bin) {
                if (std::fabs(fitted.dist(cloud[i])) < p.plane_distance) inliers.push_back(i);
              }
              ok = fit_plane(cloud, inliers, fitted, p.min_planarity);
            }
            if (ok) {
              const float rc = p.zone_edges[z] + (static_cast<float>(ring) + 0.5f) * ring_w;
              const float xc = rc * std::cos(az_c), yc = rc * std::sin(az_c);
              const bool flat_enough = fitted.n.z() >= min_nz;
              const bool continuous = std::fabs(fitted.height_at(xc, yc) - inner.height_at(xc, yc)) <= p.max_height_step;
              if (flat_enough && continuous) plane = fitted;
            }
          }
        }
        planes[b] = plane;
        for (uint32_t i : bin) {
          const float h = plane.dist(cloud[i]);
          result.height[i] = h;
          result.label[i] = h < p.plane_distance ? kGround : kObstacle;
        }
      }
    }
  }
  return result;
}

}  // namespace os_core
