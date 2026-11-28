#include "os_core/params_yaml.hpp"

#include <yaml-cpp/yaml.h>

#include <stdexcept>

namespace os_core {
namespace {

YAML::Node section(const std::string& path, const std::string& node) {
  const YAML::Node root = YAML::LoadFile(path);
  if (!root[node] || !root[node]["ros__parameters"]) {
    throw std::runtime_error(path + ": no '" + node + ": ros__parameters' section");
  }
  return root[node]["ros__parameters"];
}

template <typename T>
void get(const YAML::Node& n, const char* key, T& value) {
  if (n[key]) value = n[key].as<T>();
}

}  // namespace

GroundParams load_ground_params(const std::string& yaml_path, const std::string& node) {
  const YAML::Node n = section(yaml_path, node);
  GroundParams p;
  get(n, "sensor_height", p.sensor_height);
  get(n, "zone_edges", p.zone_edges);
  get(n, "zone_rings", p.zone_rings);
  get(n, "zone_sectors", p.zone_sectors);
  get(n, "num_lowest", p.num_lowest);
  get(n, "seed_threshold", p.seed_threshold);
  get(n, "plane_distance", p.plane_distance);
  get(n, "iterations", p.iterations);
  get(n, "max_slope_deg", p.max_slope_deg);
  get(n, "max_height_step", p.max_height_step);
  get(n, "min_points", p.min_points);
  get(n, "min_range", p.min_range);
  get(n, "min_planarity", p.min_planarity);
  return p;
}

ClusterParams load_cluster_params(const std::string& yaml_path, const std::string& node) {
  const YAML::Node n = section(yaml_path, node);
  ClusterParams p;
  get(n, "tolerance_min", p.tolerance_min);
  get(n, "tolerance_per_m", p.tolerance_per_m);
  get(n, "tolerance_max", p.tolerance_max);
  get(n, "min_points", p.min_points);
  get(n, "max_points", p.max_points);
  get(n, "max_height", p.max_height);
  get(n, "max_range", p.max_range);
  return p;
}

}  // namespace os_core
