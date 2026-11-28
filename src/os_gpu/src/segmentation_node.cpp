#include "os_gpu/segmentation_node.hpp"

#include <algorithm>
#include <chrono>
#include <rclcpp_components/register_node_macro.hpp>

namespace os_gpu {

using sensor_msgs::msg::Image;

SegmentationNode::SegmentationNode(const rclcpp::NodeOptions& options)
    : rclcpp_lifecycle::LifecycleNode("segmentation", options) {
  rcl_interfaces::msg::ParameterDescriptor d;
  d.description = "Serialized TensorRT engine (models/export_segformer.py + trtexec)";
  declare_parameter("engine_path", std::string(""), d);
  d.description = "p99 wall time per image above this is a WARN (ms)";
  declare_parameter("processing_budget_ms", 20.0, d);
}

SegmentationNode::CallbackReturn SegmentationNode::on_configure(const rclcpp_lifecycle::State&) {
  const std::string path = get_parameter("engine_path").as_string();
  budget_ms_ = get_parameter("processing_budget_ms").as_double();
  try {
    segmenter_ = std::make_unique<TrtSegmenter>(path);
  } catch (const std::exception& e) {
    RCLCPP_ERROR(get_logger(), "cannot load engine '%s': %s", path.c_str(), e.what());
    return CallbackReturn::FAILURE;
  }
  RCLCPP_INFO(get_logger(), "engine %s, input %dx%d", path.c_str(), segmenter_->input_width(),
              segmenter_->input_height());
  pub_ = create_publisher<Image>("~/output/classes", rclcpp::SensorDataQoS());
  sub_ = create_subscription<Image>("~/input/image", rclcpp::SensorDataQoS(),
                                    [this](Image::UniquePtr m) { on_image(std::move(m)); });
  diagnostics_ = std::make_unique<diagnostic_updater::Updater>(this);
  diagnostics_->setHardwareID("camera");
  diagnostics_->add("segmentation", this, &SegmentationNode::diagnose);
  return CallbackReturn::SUCCESS;
}

SegmentationNode::CallbackReturn SegmentationNode::on_activate(const rclcpp_lifecycle::State& s) {
  LifecycleNode::on_activate(s);
  return CallbackReturn::SUCCESS;
}
SegmentationNode::CallbackReturn SegmentationNode::on_deactivate(const rclcpp_lifecycle::State& s) {
  LifecycleNode::on_deactivate(s);
  return CallbackReturn::SUCCESS;
}
SegmentationNode::CallbackReturn SegmentationNode::on_cleanup(const rclcpp_lifecycle::State&) {
  sub_.reset();
  pub_.reset();
  diagnostics_.reset();
  segmenter_.reset();
  return CallbackReturn::SUCCESS;
}

void SegmentationNode::on_image(Image::UniquePtr msg) {
  if (!pub_ || !pub_->is_activated()) return;
  if (msg->encoding != "bgr8") {
    RCLCPP_ERROR_THROTTLE(get_logger(), *get_clock(), 5000, "expected bgr8, got %s", msg->encoding.c_str());
    return;
  }
  const auto t0 = std::chrono::steady_clock::now();
  float score = 0.f;
  SegmentationTiming gpu;
  auto out = std::make_unique<Image>();
  out->data = segmenter_->segment(msg->data.data(), static_cast<int>(msg->width), static_cast<int>(msg->height),
                                  static_cast<int>(msg->step), &score, &gpu);
  out->header = msg->header;
  out->width = msg->width;
  out->height = msg->height;
  out->encoding = "mono8";
  out->step = msg->width;
  pub_->publish(std::move(out));
  const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
  std::lock_guard<std::mutex> lock(stats_mutex_);
  total_ms_.push_back(ms);
  gpu_ms_.push_back(gpu.total_ms);
  if (total_ms_.size() > 100) {
    total_ms_.erase(total_ms_.begin());
    gpu_ms_.erase(gpu_ms_.begin());
  }
  last_score_ = score;
}

void SegmentationNode::diagnose(diagnostic_updater::DiagnosticStatusWrapper& stat) {
  std::lock_guard<std::mutex> lock(stats_mutex_);
  if (total_ms_.empty()) {
    stat.summary(diagnostic_msgs::msg::DiagnosticStatus::WARN, "no input yet");
    return;
  }
  std::vector<double> v = total_ms_;
  std::sort(v.begin(), v.end());
  const double p99 = v[std::min(v.size() - 1, static_cast<size_t>(0.99 * static_cast<double>(v.size())))];
  stat.add("p50_ms", v[v.size() / 2]);
  stat.add("p99_ms", p99);
  stat.add("mean_class_score", last_score_);
  std::vector<double> g = gpu_ms_;  // CUDA-event time from upload to mask download
  std::sort(g.begin(), g.end());
  stat.add("gpu_p50_ms", g[g.size() / 2]);
  stat.summary(p99 > budget_ms_ ? diagnostic_msgs::msg::DiagnosticStatus::WARN : diagnostic_msgs::msg::DiagnosticStatus::OK,
               p99 > budget_ms_ ? "p99 processing time over budget" : "within budget");
}

}  // namespace os_gpu

RCLCPP_COMPONENTS_REGISTER_NODE(os_gpu::SegmentationNode)
