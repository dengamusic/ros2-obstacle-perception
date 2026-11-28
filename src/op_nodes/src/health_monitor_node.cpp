#include "op_nodes/health_monitor_node.hpp"

#include <algorithm>
#include <cmath>
#include <lifecycle_msgs/msg/transition.hpp>
#include <rclcpp_components/register_node_macro.hpp>

#include "op_core/image_quality.hpp"

namespace op_nodes {

using diagnostic_msgs::msg::DiagnosticStatus;
using namespace std::chrono_literals;

bool FaultState::update(const std::string& reason) {
  if (reason.empty()) {
    bad_run_ = 0;
    if (faulty_ && ++good_run_ >= recover_frames_) {
      faulty_ = false;
      reason_.clear();
      return true;
    }
    return false;
  }
  good_run_ = 0;
  bad_run_ = reason == pending_ ? bad_run_ + 1 : 1;
  pending_ = reason;
  if (faulty_) {
    reason_ = reason;  // stays faulty; keep the latest cause
    return false;
  }
  if (bad_run_ >= fault_frames_) {
    faulty_ = true;
    reason_ = reason;
    return true;
  }
  return false;
}

bool FaultState::force_fault(const std::string& reason) {
  good_run_ = 0;
  if (faulty_ && reason_ == reason) return false;
  const bool changed = !faulty_;
  faulty_ = true;
  reason_ = reason;
  return changed;
}

HealthMonitorNode::HealthMonitorNode(const rclcpp::NodeOptions& options)
    : rclcpp::Node("health_monitor", options),
      camera_timeout_s_(declare_parameter("camera_timeout_s", 0.3)),
      lidar_timeout_s_(declare_parameter("lidar_timeout_s", 0.3)),
      max_input_age_s_(declare_parameter("max_input_age_s", 0.2)),
      min_brightness_(declare_parameter("min_brightness", 2.0)),
      min_norm_sharpness_(declare_parameter("min_norm_sharpness", 0.005)),
      max_frozen_diff_(declare_parameter("max_frozen_diff", 0.5)),
      min_point_ratio_(declare_parameter("min_point_ratio", 0.5)),
      managed_node_(declare_parameter("managed_node", std::string("segmentation"))),
      camera_(static_cast<int>(declare_parameter("fault_frames", 2)),
              static_cast<int>(declare_parameter("recover_frames", 5))),
      lidar_(static_cast<int>(get_parameter("fault_frames").as_int()),
             static_cast<int>(get_parameter("recover_frames").as_int())),
      diagnostics_(this) {
  image_sub_ = create_subscription<sensor_msgs::msg::Image>(
      "~/input/image", rclcpp::SensorDataQoS(), [this](sensor_msgs::msg::Image::ConstSharedPtr m) { on_image(m); });
  points_sub_ = create_subscription<sensor_msgs::msg::PointCloud2>(
      "~/input/points", rclcpp::SensorDataQoS(),
      [this](sensor_msgs::msg::PointCloud2::ConstSharedPtr m) { on_points(m); });
  events_pub_ = create_publisher<std_msgs::msg::String>("~/events", rclcpp::QoS(50).reliable());
  if (!managed_node_.empty()) {
    lifecycle_client_ = create_client<lifecycle_msgs::srv::ChangeState>("/" + managed_node_ + "/change_state");
  }
  timer_ = create_wall_timer(50ms, [this] { on_timer(); });
  diagnostics_.setHardwareID("sensors");
  diagnostics_.add("camera", this, &HealthMonitorNode::diagnose_camera);
  diagnostics_.add("lidar", this, &HealthMonitorNode::diagnose_lidar);
}

void HealthMonitorNode::on_image(sensor_msgs::msg::Image::ConstSharedPtr msg) {
  const rclcpp::Time now = this->now();
  last_image_ = now;
  std::string reason;
  if (msg->encoding != "bgr8" || msg->width < 8 || msg->height < 8) {
    reason = "unsupported_image";
  } else {
    const auto q = op_core::image_quality(msg->data.data(), static_cast<int>(msg->width), static_cast<int>(msg->height),
                                          static_cast<int>(msg->step));
    brightness_ = q.brightness;
    norm_sharpness_ = q.sharpness / std::max(q.brightness * q.brightness, 1.f);
    // Frozen-frame check on a coarse grey thumbnail (every 8th pixel of the green channel).
    std::vector<uint8_t> grey;
    grey.reserve((msg->width / 8) * (msg->height / 8));
    for (uint32_t y = 0; y < msg->height; y += 8)
      for (uint32_t x = 0; x < msg->width; x += 8) grey.push_back(msg->data[y * msg->step + 3 * x + 1]);
    double diff = 1e9;
    if (grey.size() == previous_grey_.size()) {
      double s = 0;
      for (size_t i = 0; i < grey.size(); ++i)
        s += std::abs(static_cast<int>(grey[i]) - static_cast<int>(previous_grey_[i]));
      diff = s / static_cast<double>(grey.size());
    }
    previous_grey_ = std::move(grey);

    if (q.brightness < min_brightness_)
      reason = "blackout";
    else if (norm_sharpness_ < min_norm_sharpness_)
      reason = "blur";
    else if (diff < max_frozen_diff_)
      reason = "frozen";
    else if ((now - rclcpp::Time(msg->header.stamp)).seconds() > max_input_age_s_)
      reason = "old_data";
  }
  if (camera_.update(reason)) camera_changed(msg->header.stamp);
}

void HealthMonitorNode::on_points(sensor_msgs::msg::PointCloud2::ConstSharedPtr msg) {
  const rclcpp::Time now = this->now();
  last_scan_ = now;
  const uint32_t n = msg->width * msg->height;
  std::string reason;
  if (recent_points_.size() >= 10) {
    std::vector<uint32_t> v(recent_points_.begin(), recent_points_.end());
    std::nth_element(v.begin(), v.begin() + static_cast<long>(v.size() / 2), v.end());
    if (n < min_point_ratio_ * v[v.size() / 2]) reason = "sparse";
  }
  if (reason.empty()) {  // only healthy scans define "normal"
    recent_points_.push_back(n);
    if (recent_points_.size() > 50) recent_points_.pop_front();
  }
  if (reason.empty() && (now - rclcpp::Time(msg->header.stamp)).seconds() > max_input_age_s_) reason = "old_data";
  if (lidar_.update(reason)) lidar_changed(msg->header.stamp);
}

void HealthMonitorNode::on_timer() {
  const rclcpp::Time now = this->now();
  if (last_image_ && (now - *last_image_).seconds() > camera_timeout_s_ && camera_.force_fault("stale"))
    camera_changed(now);
  if (last_scan_ && (now - *last_scan_).seconds() > lidar_timeout_s_ && lidar_.force_fault("stale")) lidar_changed(now);
}

void HealthMonitorNode::camera_changed(const rclcpp::Time& t) {
  event(camera_.faulty() ? "camera FAULT " + camera_.reason() : "camera OK", t);
  set_segmentation(!camera_.faulty());
}

void HealthMonitorNode::lidar_changed(const rclcpp::Time& t) {
  event(lidar_.faulty() ? "lidar FAULT " + lidar_.reason() : "lidar OK", t);
}

void HealthMonitorNode::set_segmentation(bool active) {
  if (!lifecycle_client_ || active == segmentation_active_) return;
  if (!lifecycle_client_->service_is_ready()) {
    RCLCPP_WARN(get_logger(), "%s lifecycle service not available; cannot %s it", managed_node_.c_str(),
                active ? "activate" : "deactivate");
    return;
  }
  auto req = std::make_shared<lifecycle_msgs::srv::ChangeState::Request>();
  req->transition.id = active ? lifecycle_msgs::msg::Transition::TRANSITION_ACTIVATE
                              : lifecycle_msgs::msg::Transition::TRANSITION_DEACTIVATE;
  segmentation_active_ = active;
  lifecycle_client_->async_send_request(
      req, [this, active](rclcpp::Client<lifecycle_msgs::srv::ChangeState>::SharedFuture f) {
        const bool ok = f.get()->success;
        event(std::string("segmentation ") + (active ? "activate" : "deactivate") + (ok ? " ok" : " FAILED"), now());
      });
}

void HealthMonitorNode::event(const std::string& text, const rclcpp::Time& t) {
  RCLCPP_INFO(get_logger(), "%s", text.c_str());
  std_msgs::msg::String m;
  char stamp[48];
  std::snprintf(stamp, sizeof(stamp), " t=%.3f", t.seconds());  // sensor/ROS time of the triggering data
  m.data = text + stamp;
  events_pub_->publish(m);
}

void HealthMonitorNode::diagnose_camera(diagnostic_updater::DiagnosticStatusWrapper& stat) {
  stat.add("brightness", brightness_);
  stat.add("normalised_sharpness", norm_sharpness_);
  stat.add("segmentation_active", segmentation_active_);
  if (!last_image_)
    stat.summary(DiagnosticStatus::WARN, "no image yet");
  else if (camera_.faulty())
    stat.summary(DiagnosticStatus::WARN, "camera fault (" + camera_.reason() + "): LiDAR-only classes");
  else
    stat.summary(DiagnosticStatus::OK, "ok");
}

void HealthMonitorNode::diagnose_lidar(diagnostic_updater::DiagnosticStatusWrapper& stat) {
  stat.add("recent_scans", recent_points_.size());
  if (!last_scan_)
    stat.summary(DiagnosticStatus::WARN, "no scan yet");
  else if (lidar_.faulty())
    stat.summary(DiagnosticStatus::ERROR, "lidar fault (" + lidar_.reason() + ")");
  else
    stat.summary(DiagnosticStatus::OK, "ok");
}

}  // namespace op_nodes

RCLCPP_COMPONENTS_REGISTER_NODE(op_nodes::HealthMonitorNode)
