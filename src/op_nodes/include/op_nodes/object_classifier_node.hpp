#pragma once

// Lifecycle component: camera-LiDAR fusion. Paints the clustered points with the camera's class mask and
// gives every object the majority class of its painted points.
//   in:  ~/input/objects   DetectedObjects   (cluster_detector)  } exact-time synchronised:
//        ~/input/clusters  PointCloud2       (cluster_detector)  } same stamp, same cluster order
//        ~/input/classes   Image mono8       (segmentation; Cityscapes train ids)
//        ~/input/camera_info CameraInfo      (P of the rectified camera)
//        tf: camera frame <- cloud frame
//   out: ~/output/objects  DetectedObjects with classes
// The LiDAR path never waits for the camera: each LiDAR frame uses the newest mask whose stamp is within
// max_mask_age_s of the scan. Without such a mask (camera down, segmentation deactivated by the health
// monitor), and for objects with too few painted points (outside the camera's view), the class comes from
// the box size (op_core::size_rule_group) with probability 0.3, so consumers can tell the two apart. Diagnostics report
// the share of frames that were fused.
#include <tf2_ros/buffer.h>
#include <tf2_ros/transform_listener.h>
#include <autoware_perception_msgs/msg/detected_objects.hpp>
#include <diagnostic_updater/diagnostic_updater.hpp>
#include <message_filters/subscriber.hpp>
#include <message_filters/sync_policies/exact_time.hpp>
#include <message_filters/synchronizer.hpp>
#include <rclcpp/rclcpp.hpp>
#include <rclcpp_lifecycle/lifecycle_node.hpp>
#include <sensor_msgs/msg/camera_info.hpp>
#include <sensor_msgs/msg/image.hpp>
#include <sensor_msgs/msg/point_cloud2.hpp>

#include <deque>
#include <memory>
#include <mutex>

#include "op_core/painting.hpp"

namespace op_nodes {

class ObjectClassifierNode : public rclcpp_lifecycle::LifecycleNode {
 public:
  using CallbackReturn = rclcpp_lifecycle::node_interfaces::LifecycleNodeInterface::CallbackReturn;
  using DetectedObjects = autoware_perception_msgs::msg::DetectedObjects;
  using PointCloud2 = sensor_msgs::msg::PointCloud2;
  using Image = sensor_msgs::msg::Image;

  explicit ObjectClassifierNode(const rclcpp::NodeOptions& options);
  CallbackReturn on_configure(const rclcpp_lifecycle::State&) override;
  CallbackReturn on_activate(const rclcpp_lifecycle::State& s) override;
  CallbackReturn on_deactivate(const rclcpp_lifecycle::State& s) override;
  CallbackReturn on_cleanup(const rclcpp_lifecycle::State&) override;
  CallbackReturn on_shutdown(const rclcpp_lifecycle::State& s) override { return on_cleanup(s); }

 private:
  using Policy = message_filters::sync_policies::ExactTime<DetectedObjects, PointCloud2>;
  void on_lidar(const DetectedObjects::ConstSharedPtr& objects, const PointCloud2::ConstSharedPtr& clusters);
  Image::ConstSharedPtr mask_for(const rclcpp::Time& stamp);
  void diagnose(diagnostic_updater::DiagnosticStatusWrapper& stat);

  // Parameters
  double max_mask_age_s_ = 0.05;
  int min_painted_ = 5;
  // Inputs
  message_filters::Subscriber<DetectedObjects, rclcpp_lifecycle::LifecycleNode> objects_sub_;
  message_filters::Subscriber<PointCloud2, rclcpp_lifecycle::LifecycleNode> clusters_sub_;
  std::unique_ptr<message_filters::Synchronizer<Policy>> sync_;
  rclcpp::Subscription<Image>::SharedPtr mask_sub_;
  rclcpp::Subscription<sensor_msgs::msg::CameraInfo>::SharedPtr info_sub_;
  std::shared_ptr<tf2_ros::Buffer> tf_buffer_;
  std::shared_ptr<tf2_ros::TransformListener> tf_listener_;
  // State
  std::mutex mutex_;
  std::deque<Image::ConstSharedPtr> masks_;
  sensor_msgs::msg::CameraInfo::ConstSharedPtr info_;
  std::array<uint8_t, 256> groups_ = op_core::cityscapes_object_groups();
  uint64_t frames_ = 0, fused_ = 0;
  std::string last_fallback_reason_ = "none";
  // Output
  rclcpp_lifecycle::LifecyclePublisher<DetectedObjects>::SharedPtr pub_;
  std::unique_ptr<diagnostic_updater::Updater> diagnostics_;
};

}  // namespace op_nodes
