cmake_minimum_required(VERSION 3.16)
project(op_nodes LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()
add_compile_options(-Wall -Wextra -Wpedantic -Wshadow -Werror)
option(OP_SANITIZE "Build with AddressSanitizer + UndefinedBehaviorSanitizer" OFF)
if(OP_SANITIZE)
  add_compile_options(-fsanitize=address,undefined -fno-omit-frame-pointer)
  add_link_options(-fsanitize=address,undefined)
endif()

find_package(ament_cmake REQUIRED)
find_package(op_core REQUIRED)
find_package(rclcpp REQUIRED)
find_package(rclcpp_lifecycle REQUIRED)
find_package(rclcpp_components REQUIRED)
find_package(sensor_msgs REQUIRED)
find_package(visualization_msgs REQUIRED)
find_package(diagnostic_updater REQUIRED)
find_package(autoware_perception_msgs REQUIRED)
find_package(message_filters REQUIRED)
find_package(tf2_ros REQUIRED)
find_package(tf2_eigen REQUIRED)
find_package(std_msgs REQUIRED)
find_package(lifecycle_msgs REQUIRED)

add_library(op_nodes SHARED
  src/cloud_conversions.cpp src/ground_segmentation_node.cpp src/cluster_detector_node.cpp
  src/object_classifier_node.cpp src/health_monitor_node.cpp src/latency_probe_node.cpp)
target_include_directories(op_nodes PUBLIC $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>)
target_link_libraries(op_nodes PUBLIC
  op_core::op_core rclcpp::rclcpp rclcpp_lifecycle::rclcpp_lifecycle rclcpp_components::component
  ${sensor_msgs_TARGETS} ${visualization_msgs_TARGETS} diagnostic_updater::diagnostic_updater
  ${autoware_perception_msgs_TARGETS} message_filters::message_filters tf2_ros::tf2_ros tf2_eigen::tf2_eigen
  ${std_msgs_TARGETS} ${lifecycle_msgs_TARGETS})
rclcpp_components_register_node(op_nodes PLUGIN "op_nodes::GroundSegmentationNode" EXECUTABLE ground_segmentation)
rclcpp_components_register_node(op_nodes PLUGIN "op_nodes::ClusterDetectorNode" EXECUTABLE cluster_detector)
rclcpp_components_register_node(op_nodes PLUGIN "op_nodes::ObjectClassifierNode" EXECUTABLE object_classifier)
rclcpp_components_register_node(op_nodes PLUGIN "op_nodes::HealthMonitorNode" EXECUTABLE health_monitor)
rclcpp_components_register_node(op_nodes PLUGIN "op_nodes::LatencyProbeNode" EXECUTABLE latency_probe)

install(TARGETS op_nodes ARCHIVE DESTINATION lib LIBRARY DESTINATION lib RUNTIME DESTINATION bin)

if(BUILD_TESTING)
  find_package(ament_cmake_gtest REQUIRED)
  ament_add_gtest(test_op_nodes test/test_cloud_conversions.cpp test/test_nodes.cpp test/test_fault_state.cpp)
  target_link_libraries(test_op_nodes op_nodes)
endif()

ament_package()
