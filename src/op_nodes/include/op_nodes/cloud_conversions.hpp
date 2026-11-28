// Conversions between sensor_msgs/PointCloud2 and the core library's types.
#pragma once

#include <cstdint>
#include <sensor_msgs/msg/point_cloud2.hpp>
#include <vector>

#include "op_core/types.hpp"

namespace op_nodes {

// Reads x, y, z and (if present) intensity as float32. Throws std::runtime_error if x/y/z are missing.
op_core::Cloud from_msg(const sensor_msgs::msg::PointCloud2& msg);

// Cloud with fields x, y, z, intensity (float32), plus each extra float32 / uint32 channel given.
// Every channel must have one value per selected point.
struct Channels {
  std::vector<std::pair<std::string, const std::vector<float>*>> f32;
  std::vector<std::pair<std::string, const std::vector<uint32_t>*>> u32;
};
sensor_msgs::msg::PointCloud2 to_msg(const op_core::Cloud& cloud, const std::vector<uint32_t>& selected,
                                     const Channels& channels, const std_msgs::msg::Header& header);

}  // namespace op_nodes
