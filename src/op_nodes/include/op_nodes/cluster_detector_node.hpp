#pragma once

// Lifecycle component: Euclidean clustering of obstacle points + L-shape boxes.
//   in:  ~/input/obstacle_points   PointCloud2 from ground_segmentation (fields height, index used if present)
//   out: ~/output/objects          autoware_perception_msgs/DetectedObjects (LiDAR-only: class UNKNOWN)
//        ~/output/clusters         PointCloud2: clustered points with `cluster_id` (1..N) and `index`
//        ~/output/markers          visualization_msgs/MarkerArray (boxes), only when someone listens
#include <autoware_perception_msgs/msg/detected_objects.hpp>
#include <diagnostic_updater/diagnostic_updater.hpp>
#include <rclcpp/rclcpp.hpp>
#include <rclcpp_lifecycle/lifecycle_node.hpp>
#include <sensor_msgs/msg/point_cloud2.hpp>
#include <sensor_msgs/point_cloud2_iterator.hpp>
#include <visualization_msgs/msg/marker_array.hpp>

#include <chrono>
#include <cmath>
#include <memory>

#include "op_core/box_fit.hpp"
#include "op_core/clustering.hpp"
#include "op_nodes/cloud_conversions.hpp"
#include "op_nodes/param_helpers.hpp"
#include "op_nodes/timing_stats.hpp"

namespace op_nodes {

using autoware_perception_msgs::msg::DetectedObject;
using autoware_perception_msgs::msg::DetectedObjects;
using autoware_perception_msgs::msg::ObjectClassification;
using autoware_perception_msgs::msg::Shape;
using CallbackReturn = rclcpp_lifecycle::node_interfaces::LifecycleNodeInterface::CallbackReturn;
using sensor_msgs::msg::PointCloud2;
using visualization_msgs::msg::MarkerArray;

class ClusterDetectorNode : public rclcpp_lifecycle::LifecycleNode {
 public:
  explicit ClusterDetectorNode(const rclcpp::NodeOptions& options)
      : rclcpp_lifecycle::LifecycleNode("cluster_detector", options) {
    const op_core::ClusterParams d;
    declare_float(*this, "tolerance_min", d.tolerance_min, 0.05, 5.0, "Linking distance near the sensor (m)");
    declare_float(*this, "tolerance_per_m", d.tolerance_per_m, 0.0, 0.2, "Linking distance added per m of range");
    declare_float(*this, "tolerance_max", d.tolerance_max, 0.05, 5.0, "Linking distance cap (m)");
    declare_int(*this, "min_points", d.min_points, 1, 100000, "Smallest cluster kept");
    declare_int(*this, "max_points", d.max_points, 1, 10000000, "Largest cluster kept");
    declare_float(*this, "max_height", d.max_height, 0.0, 20.0, "Points higher above ground are not clustered (m)");
    declare_float(*this, "max_range", d.max_range, 1.0, 200.0, "Horizontal range limit (m)");
    declare_float(*this, "processing_budget_ms", 30.0, 1.0, 1000.0, "p99 processing time above this is a WARN");
  }

  CallbackReturn on_configure(const rclcpp_lifecycle::State&) override {
    op_core::ClusterParams p;
    p.tolerance_min = get_float(*this, "tolerance_min");
    p.tolerance_per_m = get_float(*this, "tolerance_per_m");
    p.tolerance_max = get_float(*this, "tolerance_max");
    p.min_points = get_int(*this, "min_points");
    p.max_points = get_int(*this, "max_points");
    p.max_height = get_float(*this, "max_height");
    p.max_range = get_float(*this, "max_range");
    budget_ms_ = get_parameter("processing_budget_ms").as_double();
    try {
      algo_ = std::make_unique<op_core::EuclideanClustering>(p);
    } catch (const std::exception& e) {
      RCLCPP_ERROR(get_logger(), "invalid parameters: %s", e.what());
      return CallbackReturn::FAILURE;
    }
    objects_pub_ = create_publisher<DetectedObjects>("~/output/objects", rclcpp::QoS(10));
    clusters_pub_ = create_publisher<PointCloud2>("~/output/clusters", rclcpp::SensorDataQoS());
    markers_pub_ = create_publisher<MarkerArray>("~/output/markers", rclcpp::QoS(10));
    sub_ = create_subscription<PointCloud2>("~/input/obstacle_points", rclcpp::SensorDataQoS(),
                                            [this](PointCloud2::UniquePtr msg) { on_cloud(std::move(msg)); });
    diagnostics_ = std::make_unique<diagnostic_updater::Updater>(this);
    diagnostics_->setHardwareID("lidar");
    diagnostics_->add("processing_time", this, &ClusterDetectorNode::diagnose);
    return CallbackReturn::SUCCESS;
  }
  CallbackReturn on_activate(const rclcpp_lifecycle::State& s) override {
    LifecycleNode::on_activate(s);
    return CallbackReturn::SUCCESS;
  }
  CallbackReturn on_deactivate(const rclcpp_lifecycle::State& s) override {
    LifecycleNode::on_deactivate(s);
    return CallbackReturn::SUCCESS;
  }
  CallbackReturn on_cleanup(const rclcpp_lifecycle::State&) override {
    sub_.reset();
    objects_pub_.reset();
    clusters_pub_.reset();
    markers_pub_.reset();
    diagnostics_.reset();
    algo_.reset();
    return CallbackReturn::SUCCESS;
  }
  CallbackReturn on_shutdown(const rclcpp_lifecycle::State& s) override { return on_cleanup(s); }

 private:
  static bool has_field(const PointCloud2& m, const std::string& name) {
    for (const auto& f : m.fields)
      if (f.name == name) return true;
    return false;
  }

  void on_cloud(PointCloud2::UniquePtr msg) {
    if (!objects_pub_ || !objects_pub_->is_activated()) return;
    const auto t0 = std::chrono::steady_clock::now();
    op_core::Cloud cloud;
    try {
      cloud = from_msg(*msg);
    } catch (const std::exception& e) {
      RCLCPP_ERROR_THROTTLE(get_logger(), *get_clock(), 5000, "dropping cloud: %s", e.what());
      return;
    }
    std::vector<float> height;
    if (has_field(*msg, "height")) {
      height.reserve(cloud.size());
      for (sensor_msgs::PointCloud2ConstIterator<float> it(*msg, "height"); it != it.end(); ++it) height.push_back(*it);
    }
    std::vector<uint32_t> source_index(cloud.size());
    if (has_field(*msg, "index")) {
      size_t k = 0;
      for (sensor_msgs::PointCloud2ConstIterator<uint32_t> it(*msg, "index"); it != it.end(); ++it)
        source_index[k++] = *it;
    } else {
      for (uint32_t k = 0; k < cloud.size(); ++k) source_index[k] = k;
    }

    const auto clusters = algo_->cluster(cloud, std::vector<uint8_t>(cloud.size(), 1), height);

    DetectedObjects objects;
    objects.header = msg->header;
    std::vector<uint32_t> selected, cluster_id, index;
    for (size_t c = 0; c < clusters.size(); ++c) {
      const op_core::Box b = op_core::fit_box(cloud, clusters[c]);
      objects.objects.push_back(to_object(b));
      for (uint32_t i : clusters[c]) {
        selected.push_back(i);
        cluster_id.push_back(static_cast<uint32_t>(c + 1));
        index.push_back(source_index[i]);
      }
    }
    if (markers_pub_->get_subscription_count() > 0) markers_pub_->publish(to_markers(objects));
    objects_pub_->publish(std::move(objects));
    Channels ch;
    ch.u32 = {{"cluster_id", &cluster_id}, {"index", &index}};
    clusters_pub_->publish(std::make_unique<PointCloud2>(to_msg(cloud, selected, ch, msg->header)));
    timing_.add(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
  }

  static DetectedObject to_object(const op_core::Box& b) {
    DetectedObject o;
    o.existence_probability = 1.0f;  // geometric detector: no learned score
    ObjectClassification cls;
    cls.label = ObjectClassification::UNKNOWN;
    cls.probability = 1.0f;
    o.classification.push_back(cls);
    auto& pose = o.kinematics.pose_with_covariance.pose;
    pose.position.x = b.cx;
    pose.position.y = b.cy;
    pose.position.z = b.cz;
    pose.orientation.z = std::sin(0.5 * b.yaw);
    pose.orientation.w = std::cos(0.5 * b.yaw);
    o.kinematics.has_position_covariance = false;
    o.kinematics.orientation_availability = autoware_perception_msgs::msg::DetectedObjectKinematics::UNAVAILABLE;
    o.kinematics.has_twist = false;
    o.shape.type = Shape::BOUNDING_BOX;
    o.shape.dimensions.x = b.length;
    o.shape.dimensions.y = b.width;
    o.shape.dimensions.z = b.height;
    return o;
  }

  static MarkerArray to_markers(const DetectedObjects& objects) {
    MarkerArray arr;
    visualization_msgs::msg::Marker clear;
    clear.header = objects.header;
    clear.action = visualization_msgs::msg::Marker::DELETEALL;
    arr.markers.push_back(clear);
    int id = 0;
    for (const auto& o : objects.objects) {
      visualization_msgs::msg::Marker m;
      m.header = objects.header;
      m.ns = "obstacles";
      m.id = id++;
      m.type = visualization_msgs::msg::Marker::CUBE;
      m.pose = o.kinematics.pose_with_covariance.pose;
      m.scale = o.shape.dimensions;
      m.color.r = 1.0f;
      m.color.g = 0.5f;
      m.color.a = 0.4f;
      arr.markers.push_back(m);
    }
    return arr;
  }

  void diagnose(diagnostic_updater::DiagnosticStatusWrapper& stat) {
    if (timing_.empty()) {
      stat.summary(diagnostic_msgs::msg::DiagnosticStatus::WARN, "no input yet");
      return;
    }
    const double p99 = timing_.percentile(0.99);
    stat.add("p50_ms", timing_.percentile(0.5));
    stat.add("p99_ms", p99);
    stat.add("budget_ms", budget_ms_);
    stat.summary(
        p99 > budget_ms_ ? diagnostic_msgs::msg::DiagnosticStatus::WARN : diagnostic_msgs::msg::DiagnosticStatus::OK,
        p99 > budget_ms_ ? "p99 processing time over budget" : "within budget");
  }

  std::unique_ptr<op_core::EuclideanClustering> algo_;
  rclcpp_lifecycle::LifecyclePublisher<DetectedObjects>::SharedPtr objects_pub_;
  rclcpp_lifecycle::LifecyclePublisher<PointCloud2>::SharedPtr clusters_pub_;
  rclcpp_lifecycle::LifecyclePublisher<MarkerArray>::SharedPtr markers_pub_;
  rclcpp::Subscription<PointCloud2>::SharedPtr sub_;
  std::unique_ptr<diagnostic_updater::Updater> diagnostics_;
  TimingStats timing_;
  double budget_ms_ = 30.0;
};

}  // namespace op_nodes
