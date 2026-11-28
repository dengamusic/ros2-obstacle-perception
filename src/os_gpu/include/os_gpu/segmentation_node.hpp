#pragma once

// Lifecycle component: semantic segmentation of the camera image on the GPU (TensorRT).
//   in:  ~/input/image     sensor_msgs/Image, bgr8 (other encodings are rejected), SensorDataQoS
//   out: ~/output/classes  sensor_msgs/Image, mono8, Cityscapes train ids at the input's resolution, same header
// The engine is loaded on configure (parameter engine_path); a missing or mismatched engine fails configure.
#include <diagnostic_updater/diagnostic_updater.hpp>
#include <rclcpp/rclcpp.hpp>
#include <rclcpp_lifecycle/lifecycle_node.hpp>
#include <sensor_msgs/msg/image.hpp>

#include <memory>
#include <mutex>

#include "os_gpu/trt_segmenter.hpp"

namespace os_gpu {

class SegmentationNode : public rclcpp_lifecycle::LifecycleNode {
 public:
  using CallbackReturn = rclcpp_lifecycle::node_interfaces::LifecycleNodeInterface::CallbackReturn;
  explicit SegmentationNode(const rclcpp::NodeOptions& options);

  CallbackReturn on_configure(const rclcpp_lifecycle::State&) override;
  CallbackReturn on_activate(const rclcpp_lifecycle::State& s) override;
  CallbackReturn on_deactivate(const rclcpp_lifecycle::State& s) override;
  CallbackReturn on_cleanup(const rclcpp_lifecycle::State&) override;
  CallbackReturn on_shutdown(const rclcpp_lifecycle::State& s) override { return on_cleanup(s); }

 private:
  void on_image(sensor_msgs::msg::Image::UniquePtr msg);
  void diagnose(diagnostic_updater::DiagnosticStatusWrapper& stat);

  std::unique_ptr<TrtSegmenter> segmenter_;
  rclcpp_lifecycle::LifecyclePublisher<sensor_msgs::msg::Image>::SharedPtr pub_;
  rclcpp::Subscription<sensor_msgs::msg::Image>::SharedPtr sub_;
  std::unique_ptr<diagnostic_updater::Updater> diagnostics_;
  std::mutex stats_mutex_;
  std::vector<double> total_ms_, gpu_ms_;
  float last_score_ = 0.f;
  double budget_ms_ = 20.0;
};

}  // namespace os_gpu
