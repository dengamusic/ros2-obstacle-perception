#pragma once

// Sensor health monitor and degraded-mode manager.
//
// Camera (per frame):  blackout   brightness < min_brightness
//                      blur       var(Laplacian) / brightness^2 < min_norm_sharpness  (contrast-invariant)
//                      frozen     mean |frame - previous frame| < max_frozen_diff     (driver repeating a frame)
//                      stale      no image for camera_timeout_s
// LiDAR:               stale      no scan for lidar_timeout_s
//                      sparse     point count < min_point_ratio x median of recent scans (blocked sector, loss)
// Both:                old data   header stamp older than max_input_age_s when it arrives
//
// A fault is declared after `fault_frames` consecutive bad frames (timeouts immediately) and cleared after
// `recover_frames` good ones. Camera fault -> the managed segmentation node is DEACTIVATED through its
// lifecycle, so the object classifier falls back to LiDAR-only classes; camera recovery -> ACTIVATED again.
// A LiDAR fault has no fallback (it is the primary sensor): it is reported as ERROR for the planner.
//
// Outputs: /diagnostics (camera, lidar) and ~/events (std_msgs/String, one line per state change, e.g.
// "camera FAULT blur t=1600000012.100" / "camera OK t=..."; t is the header stamp of the frame that decided it,
// or ROS time for timeouts), which the SIL tests use to time detection and recovery in sensor time.
#include <diagnostic_updater/diagnostic_updater.hpp>
#include <lifecycle_msgs/srv/change_state.hpp>
#include <rclcpp/rclcpp.hpp>
#include <sensor_msgs/msg/image.hpp>
#include <sensor_msgs/msg/point_cloud2.hpp>
#include <std_msgs/msg/string.hpp>

#include <deque>
#include <optional>
#include <string>
#include <vector>

namespace op_nodes {

// Debounced fault state of one sensor. Pure logic, unit-tested without ROS.
class FaultState {
 public:
  FaultState(int fault_frames, int recover_frames) : fault_frames_(fault_frames), recover_frames_(recover_frames) {}
  // Feed one observation (empty reason = good). Returns true if the state changed.
  bool update(const std::string& reason);
  // Immediate fault (timeouts): no debouncing.
  bool force_fault(const std::string& reason);
  bool faulty() const { return faulty_; }
  const std::string& reason() const { return reason_; }

 private:
  int fault_frames_, recover_frames_;
  int bad_run_ = 0, good_run_ = 0;
  bool faulty_ = false;
  std::string reason_, pending_;
};

class HealthMonitorNode : public rclcpp::Node {
 public:
  explicit HealthMonitorNode(const rclcpp::NodeOptions& options);

 private:
  void on_image(sensor_msgs::msg::Image::ConstSharedPtr msg);
  void on_points(sensor_msgs::msg::PointCloud2::ConstSharedPtr msg);
  void on_timer();
  void camera_changed(const rclcpp::Time& t);
  void lidar_changed(const rclcpp::Time& t);
  void set_segmentation(bool active);
  void event(const std::string& text, const rclcpp::Time& t);
  void diagnose_camera(diagnostic_updater::DiagnosticStatusWrapper& stat);
  void diagnose_lidar(diagnostic_updater::DiagnosticStatusWrapper& stat);

  // Parameters
  double camera_timeout_s_, lidar_timeout_s_, max_input_age_s_;
  double min_brightness_, min_norm_sharpness_, max_frozen_diff_, min_point_ratio_;
  std::string managed_node_;
  // State
  FaultState camera_, lidar_;
  std::optional<rclcpp::Time> last_image_, last_scan_;
  std::vector<uint8_t> previous_grey_;
  std::deque<uint32_t> recent_points_;
  float brightness_ = 0.f, norm_sharpness_ = 0.f;
  bool segmentation_active_ = true;
  // ROS
  rclcpp::Subscription<sensor_msgs::msg::Image>::SharedPtr image_sub_;
  rclcpp::Subscription<sensor_msgs::msg::PointCloud2>::SharedPtr points_sub_;
  rclcpp::Publisher<std_msgs::msg::String>::SharedPtr events_pub_;
  rclcpp::Client<lifecycle_msgs::srv::ChangeState>::SharedPtr lifecycle_client_;
  rclcpp::TimerBase::SharedPtr timer_;
  diagnostic_updater::Updater diagnostics_;
};

}  // namespace op_nodes
