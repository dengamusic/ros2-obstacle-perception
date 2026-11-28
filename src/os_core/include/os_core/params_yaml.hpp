// Load algorithm parameters from the same ROS 2 parameter file the nodes use
// (os_bringup/config/perception.yaml), so offline evaluation and the running stack cannot drift apart.
// Keys missing from the file keep the struct defaults.
#pragma once

#include <string>

#include "os_core/clustering.hpp"
#include "os_core/ground_segmentation.hpp"

namespace os_core {

GroundParams load_ground_params(const std::string& yaml_path, const std::string& node = "ground_segmentation");
ClusterParams load_cluster_params(const std::string& yaml_path, const std::string& node = "cluster_detector");

}  // namespace os_core
