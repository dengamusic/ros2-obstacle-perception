#include "os_nodes/object_classifier_node.hpp"

#include <rclcpp_components/register_node_macro.hpp>
#include <sensor_msgs/point_cloud2_iterator.hpp>
#include <tf2_eigen/tf2_eigen.hpp>

#include "os_nodes/cloud_conversions.hpp"

namespace os_nodes {

using autoware_perception_msgs::msg::ObjectClassification;

namespace {

uint8_t autoware_label(uint8_t group) {
  switch (group) {
    case os_core::kVehicle:
      return ObjectClassification::CAR;
    case os_core::kPedestrian:
      return ObjectClassification::PEDESTRIAN;
    case os_core::kTwoWheeler:
      return ObjectClassification::BICYCLE;
    default:
      return ObjectClassification::UNKNOWN;  // background structure or too few painted points
  }
}

// Probability attached to size-rule classes, so consumers can tell LiDAR-only classes from camera classes.
constexpr float kFallbackProbability = 0.3f;

os_core::Box box_of(const autoware_perception_msgs::msg::DetectedObject& o) {
  os_core::Box b;
  b.length = static_cast<float>(o.shape.dimensions.x);
  b.width = static_cast<float>(o.shape.dimensions.y);
  b.height = static_cast<float>(o.shape.dimensions.z);
  return b;
}

}  // namespace

ObjectClassifierNode::ObjectClassifierNode(const rclcpp::NodeOptions& options)
    : rclcpp_lifecycle::LifecycleNode("object_classifier", options) {
  rcl_interfaces::msg::ParameterDescriptor d;
  d.description = "Newest usable mask may be at most this far from the scan's stamp (s)";
  declare_parameter("max_mask_age_s", 0.05, d);
  d.description = "Painted points needed before a cluster's class is trusted";
  declare_parameter("min_painted", 5, d);
}

ObjectClassifierNode::CallbackReturn ObjectClassifierNode::on_configure(const rclcpp_lifecycle::State&) {
  max_mask_age_s_ = get_parameter("max_mask_age_s").as_double();
  min_painted_ = static_cast<int>(get_parameter("min_painted").as_int());
  tf_buffer_ = std::make_shared<tf2_ros::Buffer>(get_clock());
  tf_listener_ = std::make_shared<tf2_ros::TransformListener>(*tf_buffer_);
  pub_ = create_publisher<DetectedObjects>("~/output/objects", rclcpp::QoS(10));
  const rclcpp::QoS sensor = rclcpp::SensorDataQoS();
  objects_sub_.subscribe(this, "~/input/objects", rclcpp::QoS(10).get_rmw_qos_profile());
  clusters_sub_.subscribe(this, "~/input/clusters", sensor.get_rmw_qos_profile());
  sync_ = std::make_unique<message_filters::Synchronizer<Policy>>(Policy(10), objects_sub_, clusters_sub_);
  sync_->registerCallback(&ObjectClassifierNode::on_lidar, this);
  mask_sub_ = create_subscription<Image>("~/input/classes", sensor, [this](Image::ConstSharedPtr m) {
    std::lock_guard<std::mutex> lock(mutex_);
    masks_.push_back(std::move(m));
    while (masks_.size() > 10) masks_.pop_front();
  });
  info_sub_ = create_subscription<sensor_msgs::msg::CameraInfo>("~/input/camera_info", rclcpp::QoS(1),
                                                                [this](sensor_msgs::msg::CameraInfo::ConstSharedPtr m) {
                                                                  std::lock_guard<std::mutex> lock(mutex_);
                                                                  info_ = std::move(m);
                                                                });
  diagnostics_ = std::make_unique<diagnostic_updater::Updater>(this);
  diagnostics_->setHardwareID("fusion");
  diagnostics_->add("camera_fusion", this, &ObjectClassifierNode::diagnose);
  return CallbackReturn::SUCCESS;
}

ObjectClassifierNode::CallbackReturn ObjectClassifierNode::on_activate(const rclcpp_lifecycle::State& s) {
  LifecycleNode::on_activate(s);
  return CallbackReturn::SUCCESS;
}
ObjectClassifierNode::CallbackReturn ObjectClassifierNode::on_deactivate(const rclcpp_lifecycle::State& s) {
  LifecycleNode::on_deactivate(s);
  return CallbackReturn::SUCCESS;
}
ObjectClassifierNode::CallbackReturn ObjectClassifierNode::on_cleanup(const rclcpp_lifecycle::State&) {
  sync_.reset();
  objects_sub_.unsubscribe();
  clusters_sub_.unsubscribe();
  mask_sub_.reset();
  info_sub_.reset();
  tf_listener_.reset();
  tf_buffer_.reset();
  pub_.reset();
  diagnostics_.reset();
  std::lock_guard<std::mutex> lock(mutex_);
  masks_.clear();
  info_.reset();
  return CallbackReturn::SUCCESS;
}

ObjectClassifierNode::Image::ConstSharedPtr ObjectClassifierNode::mask_for(const rclcpp::Time& stamp) {
  std::lock_guard<std::mutex> lock(mutex_);
  Image::ConstSharedPtr best;
  double best_dt = max_mask_age_s_;
  for (const auto& m : masks_) {
    const double dt = std::fabs((rclcpp::Time(m->header.stamp) - stamp).seconds());
    if (dt <= best_dt) {
      best_dt = dt;
      best = m;
    }
  }
  return best;
}

void ObjectClassifierNode::on_lidar(const DetectedObjects::ConstSharedPtr& objects,
                                    const PointCloud2::ConstSharedPtr& clusters) {
  if (!pub_ || !pub_->is_activated()) return;
  ++frames_;
  auto out = std::make_unique<DetectedObjects>(*objects);
  const Image::ConstSharedPtr mask = mask_for(objects->header.stamp);
  sensor_msgs::msg::CameraInfo::ConstSharedPtr info;
  {
    std::lock_guard<std::mutex> lock(mutex_);
    info = info_;
  }
  std::string reason;
  if (!mask)
    reason = "no camera mask within max_mask_age_s";
  else if (!info)
    reason = "no camera_info";
  else if (mask->encoding != "mono8")
    reason = "mask is not mono8";

  Eigen::Isometry3d cam_from_cloud;
  if (reason.empty()) {
    try {
      cam_from_cloud = tf2::transformToEigen(
          tf_buffer_->lookupTransform(mask->header.frame_id, clusters->header.frame_id, tf2::TimePointZero));
    } catch (const tf2::TransformException& e) {
      reason = std::string("tf: ") + e.what();
    }
  }
  if (!reason.empty()) {
    // LiDAR-only fallback: class from box size, with a low probability so consumers can tell it apart.
    last_fallback_reason_ = reason;
    for (auto& o : out->objects) {
      ObjectClassification oc;
      oc.label = autoware_label(os_core::size_rule_group(box_of(o)));
      oc.probability = kFallbackProbability;
      o.classification.assign(1, oc);
    }
    pub_->publish(std::move(out));
    return;
  }

  // P (3x4, rectified camera) * T (camera <- cloud) -> cloud-frame projection.
  os_core::Projection P{};
  const Eigen::Matrix4d T = cam_from_cloud.matrix();
  for (int r = 0; r < 3; ++r)
    for (int c = 0; c < 4; ++c) {
      double v = 0;
      for (int k = 0; k < 4; ++k) v += info->p[static_cast<size_t>(r * 4 + k)] * T(k, c);
      P[static_cast<size_t>(r * 4 + c)] = v;
    }
  const os_core::Cloud cloud = from_msg(*clusters);
  const auto painted =
      os_core::paint(cloud, P, {static_cast<int>(mask->width), static_cast<int>(mask->height), mask->data.data()});

  // Clustered points arrive grouped by cluster_id 1..N, in the same order as the objects.
  std::vector<std::vector<uint32_t>> members(out->objects.size());
  sensor_msgs::PointCloud2ConstIterator<uint32_t> id(*clusters, "cluster_id");
  for (uint32_t i = 0; id != id.end(); ++id, ++i) {
    if (*id >= 1 && *id <= members.size()) members[*id - 1].push_back(i);
  }
  for (size_t c = 0; c < out->objects.size(); ++c) {
    auto& o = out->objects[c];
    const os_core::Vote v = os_core::vote(painted, members[c], groups_, static_cast<uint32_t>(min_painted_));
    ObjectClassification oc;
    if (v.cls == os_core::kUnpainted) {  // outside the image or too few painted points: LiDAR-only class
      oc.label = autoware_label(os_core::size_rule_group(box_of(o)));
      oc.probability = kFallbackProbability;
    } else {
      oc.label = autoware_label(v.cls);
      oc.probability = v.fraction;
    }
    o.classification.assign(1, oc);
  }
  ++fused_;
  pub_->publish(std::move(out));
}

void ObjectClassifierNode::diagnose(diagnostic_updater::DiagnosticStatusWrapper& stat) {
  stat.add("frames", frames_);
  stat.add("fused", fused_);
  stat.add("last_fallback_reason", last_fallback_reason_);
  if (frames_ == 0) {
    stat.summary(diagnostic_msgs::msg::DiagnosticStatus::WARN, "no LiDAR input yet");
  } else if (fused_ < frames_) {
    stat.summary(diagnostic_msgs::msg::DiagnosticStatus::WARN, "some frames LiDAR-only: " + last_fallback_reason_);
  } else {
    stat.summary(diagnostic_msgs::msg::DiagnosticStatus::OK, "all frames fused");
  }
  frames_ = fused_ = 0;  // per diagnostic period
}

}  // namespace os_nodes

RCLCPP_COMPONENTS_REGISTER_NODE(os_nodes::ObjectClassifierNode)
