// Readers for the KITTI / SemanticKITTI on-disk formats (used by the offline runner and tests).
#pragma once

#include <string>

#include "op_core/types.hpp"

namespace op_core {

// Velodyne scan: float32 x, y, z, reflectance per point.
Cloud read_kitti_scan(const std::string& path);

}  // namespace op_core
