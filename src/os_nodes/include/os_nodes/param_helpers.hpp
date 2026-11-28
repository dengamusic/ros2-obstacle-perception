// Parameter declaration with descriptors (description + allowed range), so `ros2 param describe` documents
// every knob and out-of-range values are rejected by ROS before they reach the algorithm.
#pragma once

#include <rclcpp_lifecycle/lifecycle_node.hpp>
#include <string>
#include <vector>

namespace os_nodes {

inline void declare_float(rclcpp_lifecycle::LifecycleNode& n, const std::string& name, double def, double lo,
                          double hi, const std::string& desc) {
  rcl_interfaces::msg::ParameterDescriptor d;
  d.description = desc;
  rcl_interfaces::msg::FloatingPointRange r;
  r.from_value = lo;
  r.to_value = hi;
  d.floating_point_range.push_back(r);
  n.declare_parameter(name, def, d);
}

inline void declare_int(rclcpp_lifecycle::LifecycleNode& n, const std::string& name, int64_t def, int64_t lo,
                        int64_t hi, const std::string& desc) {
  rcl_interfaces::msg::ParameterDescriptor d;
  d.description = desc;
  rcl_interfaces::msg::IntegerRange r;
  r.from_value = lo;
  r.to_value = hi;
  d.integer_range.push_back(r);
  n.declare_parameter(name, def, d);
}

template <typename T>
void declare_param(rclcpp_lifecycle::LifecycleNode& n, const std::string& name, const T& def, const std::string& desc) {
  rcl_interfaces::msg::ParameterDescriptor d;
  d.description = desc;
  n.declare_parameter(name, def, d);
}

inline float get_float(rclcpp_lifecycle::LifecycleNode& n, const std::string& name) {
  return static_cast<float>(n.get_parameter(name).as_double());
}
inline int get_int(rclcpp_lifecycle::LifecycleNode& n, const std::string& name) {
  return static_cast<int>(n.get_parameter(name).as_int());
}
inline std::vector<float> get_float_vector(rclcpp_lifecycle::LifecycleNode& n, const std::string& name) {
  const auto v = n.get_parameter(name).as_double_array();
  return {v.begin(), v.end()};
}
inline std::vector<int> get_int_vector(rclcpp_lifecycle::LifecycleNode& n, const std::string& name) {
  const rclcpp::Parameter param = n.get_parameter(name);  // as_integer_array() refers into this object
  std::vector<int> out;
  for (int64_t x : param.as_integer_array()) out.push_back(static_cast<int>(x));
  return out;
}

}  // namespace os_nodes
