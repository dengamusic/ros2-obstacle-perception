#include "synthetic.hpp"

#include <cmath>

namespace os_core::test {

Scene make_scene(const std::vector<SyntheticBox>& boxes, float sensor_height, float slope, float spacing) {
  Scene s;
  auto ground_z = [&](float x) { return -sensor_height + slope * x; };
  for (float x = -45.f; x <= 45.f; x += spacing) {
    for (float y = -45.f; y <= 45.f; y += spacing) {
      const float r = std::hypot(x, y);
      if (r < 3.f || r > 45.f) continue;
      s.cloud.push_back({x, y, ground_z(x), 0.f});
      s.truth.push_back(-1);
    }
  }
  for (size_t k = 0; k < boxes.size(); ++k) {
    const SyntheticBox& b = boxes[k];
    const float c = std::cos(b.yaw), sn = std::sin(b.yaw);
    const float z0 = ground_z(b.cx) + 0.3f;  // body starts above the ground, like a car's sill
    auto emit = [&](float u, float v, float z) {
      s.cloud.push_back({b.cx + c * u - sn * v, b.cy + sn * u + c * v, z, 0.f});
      s.truth.push_back(static_cast<int>(k));
    };
    const float step = spacing / 2.f;
    for (float z = z0; z <= z0 + b.height; z += step) {
      for (float u = -b.length / 2; u <= b.length / 2; u += step) {
        emit(u, -b.width / 2, z);
        emit(u, b.width / 2, z);
      }
      for (float v = -b.width / 2; v <= b.width / 2; v += step) {
        emit(-b.length / 2, v, z);
        emit(b.length / 2, v, z);
      }
    }
    for (float u = -b.length / 2; u <= b.length / 2; u += step) {
      for (float v = -b.width / 2; v <= b.width / 2; v += step) emit(u, v, z0 + b.height);
    }
  }
  return s;
}

}  // namespace os_core::test
