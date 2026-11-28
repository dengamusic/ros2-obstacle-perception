// Plain data types shared by the core algorithms. No ROS, no PCL.
#pragma once

#include <cstdint>
#include <vector>

namespace os_core {

struct Point {
  float x;
  float y;
  float z;
  float intensity;
};

using Cloud = std::vector<Point>;

// Oriented 3D box. Yaw is about +z of the cloud frame; length is along the yaw direction.
struct Box {
  float cx = 0.f, cy = 0.f, cz = 0.f;
  float length = 0.f, width = 0.f, height = 0.f;
  float yaw = 0.f;
};

// One obstacle: the indices of its points in the input cloud and its box.
struct Obstacle {
  std::vector<uint32_t> indices;
  Box box;
};

}  // namespace os_core
