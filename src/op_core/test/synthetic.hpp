// Small synthetic scenes with known truth for unit tests.
#pragma once

#include <cstdint>
#include <vector>

#include "op_core/types.hpp"

namespace op_core::test {

struct SyntheticBox {
  float cx, cy, length, width, height, yaw;
};

struct Scene {
  Cloud cloud;
  std::vector<int> truth;  // -1 ground, k >= 0 index of the box the point lies on
};

// Ground: a grid of points on z = -sensor_height + slope * x, from 3 m to 45 m; boxes: points on their
// vertical faces and roof, standing on that ground. Deterministic.
Scene make_scene(const std::vector<SyntheticBox>& boxes, float sensor_height = 1.73f, float slope = 0.f,
                 float spacing = 0.2f);

}  // namespace op_core::test
