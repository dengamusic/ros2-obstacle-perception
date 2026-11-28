#pragma once

// Lifecycle component: ground segmentation of a LiDAR cloud.
//   in:  ~/input/points            sensor_msgs/PointCloud2 (x, y, z[, intensity]), SensorDataQoS
//   out: ~/output/obstacle_points  non-ground points + fields `height` (m above local ground) and `index`
//                                  (position in the input cloud, so results can be traced back to the scan)
//        ~/output/ground_points
// Parameters are the op_core::GroundParams fields; they are read on configure (reconfigure via the lifecycle).
#include <diagnostic_updater/diagnostic_updater.hpp>
#include <rclcpp/rclcpp.hpp>
#include <rclcpp_lifecycle/lifecycle_node.hpp>
#include <sensor_msgs/msg/point_cloud2.hpp>

#include <chrono>
#include <memory>

#include "op_core/ground_segmentation.hpp"
#include "op_nodes/cloud_conversions.hpp"
#include "op_nodes/param_helpers.hpp"
#include "op_nodes/timing_stats.hpp"

namespace op_nodes {

using CallbackReturn = rclcpp_lifecycle::node_interfaces::LifecycleNodeInterface::CallbackReturn;
using sensor_msgs::msg::PointCloud2;

class GroundSegmentationNode : public rclcpp_lifecycle::LifecycleNode {
 public:
  explicit GroundSegmentationNode(const rclcpp::NodeOptions& options)
      : rclcpp_lifecycle::LifecycleNode("ground_segmentation", options) {
    const op_core::GroundParams d;
    declare_float(*this, "sensor_height", d.sensor_height, 0.0, 5.0, "Nominal LiDAR height above ground (m)");
    declare_param(*this, "zone_edges", std::vector<double>(d.zone_edges.begin(), d.zone_edges.end()),
                  "Concentric zone boundaries (m), one more than zones");
    declare_param(*this, "zone_rings", std::vector<int64_t>(d.zone_rings.begin(), d.zone_rings.end()),
                  "Rings per zone");
    declare_param(*this, "zone_sectors", std::vector<int64_t>(d.zone_sectors.begin(), d.zone_sectors.end()),
                  "Sectors per zone");
    declare_int(*this, "num_lowest", d.num_lowest, 1, 1000, "Points in the lowest-point representative");
    declare_float(*this, "seed_threshold", d.seed_threshold, 0.0, 2.0, "Seed height above the representative (m)");
    declare_float(*this, "plane_distance", d.plane_distance, 0.0, 1.0, "Max height above plane for ground (m)");
    declare_int(*this, "iterations", d.iterations, 1, 10, "Plane refits per bin");
    declare_float(*this, "max_slope_deg", d.max_slope_deg, 0.0, 45.0, "Max tilt of an accepted plane (deg)");
    declare_float(*this, "max_height_step", d.max_height_step, 0.0, 5.0, "Max plane height jump vs inner bin (m)");
    declare_int(*this, "min_points", d.min_points, 3, 10000, "Min points to fit a bin plane");
    declare_float(*this, "min_range", d.min_range, 0.0, 20.0, "Points closer than this are ignored (m)");
    declare_float(*this, "min_planarity", d.min_planarity, 0.0, 1.0,
                  "Reject near-collinear plane fits below this ratio");
    declare_float(*this, "processing_budget_ms", 30.0, 1.0, 1000.0, "p99 processing time above this is a WARN");
  }

  CallbackReturn on_configure(const rclcpp_lifecycle::State&) override {
    op_core::GroundParams p;
    p.sensor_height = get_float(*this, "sensor_height");
    p.zone_edges = get_float_vector(*this, "zone_edges");
    p.zone_rings = get_int_vector(*this, "zone_rings");
    p.zone_sectors = get_int_vector(*this, "zone_sectors");
    p.num_lowest = get_int(*this, "num_lowest");
    p.seed_threshold = get_float(*this, "seed_threshold");
    p.plane_distance = get_float(*this, "plane_distance");
    p.iterations = get_int(*this, "iterations");
    p.max_slope_deg = get_float(*this, "max_slope_deg");
    p.max_height_step = get_float(*this, "max_height_step");
    p.min_points = get_int(*this, "min_points");
    p.min_range = get_float(*this, "min_range");
    p.min_planarity = get_float(*this, "min_planarity");
    budget_ms_ = get_parameter("processing_budget_ms").as_double();
    try {
      algo_ = std::make_unique<op_core::GroundSegmentation>(p);
    } catch (const std::exception& e) {
      RCLCPP_ERROR(get_logger(), "invalid parameters: %s", e.what());
      return CallbackReturn::FAILURE;
    }
    obstacle_pub_ = create_publisher<PointCloud2>("~/output/obstacle_points", rclcpp::SensorDataQoS());
    ground_pub_ = create_publisher<PointCloud2>("~/output/ground_points", rclcpp::SensorDataQoS());
    sub_ = create_subscription<PointCloud2>("~/input/points", rclcpp::SensorDataQoS(),
                                            [this](PointCloud2::UniquePtr msg) { on_cloud(std::move(msg)); });
    diagnostics_ = std::make_unique<diagnostic_updater::Updater>(this);
    diagnostics_->setHardwareID("lidar");
    diagnostics_->add("processing_time", this, &GroundSegmentationNode::diagnose);
    return CallbackReturn::SUCCESS;
  }

  CallbackReturn on_activate(const rclcpp_lifecycle::State& s) override {
    LifecycleNode::on_activate(s);  // activates the lifecycle publishers
    return CallbackReturn::SUCCESS;
  }
  CallbackReturn on_deactivate(const rclcpp_lifecycle::State& s) override {
    LifecycleNode::on_deactivate(s);
    return CallbackReturn::SUCCESS;
  }
  CallbackReturn on_cleanup(const rclcpp_lifecycle::State&) override {
    sub_.reset();
    obstacle_pub_.reset();
    ground_pub_.reset();
    diagnostics_.reset();
    algo_.reset();
    return CallbackReturn::SUCCESS;
  }
  CallbackReturn on_shutdown(const rclcpp_lifecycle::State& s) override { return on_cleanup(s); }

 private:
  void on_cloud(PointCloud2::UniquePtr msg) {
    if (!obstacle_pub_ || !obstacle_pub_->is_activated()) return;
    const auto t0 = std::chrono::steady_clock::now();
    op_core::Cloud cloud;
    try {
      cloud = from_msg(*msg);
    } catch (const std::exception& e) {
      RCLCPP_ERROR_THROTTLE(get_logger(), *get_clock(), 5000, "dropping cloud: %s", e.what());
      return;
    }
    const op_core::GroundResult r = algo_->segment(cloud);

    std::vector<uint32_t> obstacle, ground;
    std::vector<float> height;
    for (uint32_t i = 0; i < cloud.size(); ++i) {
      if (r.label[i] == op_core::kObstacle) {
        obstacle.push_back(i);
        height.push_back(r.height[i]);
      } else if (r.label[i] == op_core::kGround) {
        ground.push_back(i);
      }
    }
    Channels ch;
    ch.f32 = {{"height", &height}};
    ch.u32 = {{"index", &obstacle}};
    obstacle_pub_->publish(std::make_unique<PointCloud2>(to_msg(cloud, obstacle, ch, msg->header)));
    if (ground_pub_->get_subscription_count() > 0) {
      ground_pub_->publish(std::make_unique<PointCloud2>(to_msg(cloud, ground, {}, msg->header)));
    }
    timing_.add(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
  }

  void diagnose(diagnostic_updater::DiagnosticStatusWrapper& stat) {
    if (timing_.empty()) {
      stat.summary(diagnostic_msgs::msg::DiagnosticStatus::WARN, "no input yet");
      return;
    }
    const double p50 = timing_.percentile(0.5), p99 = timing_.percentile(0.99);
    stat.add("p50_ms", p50);
    stat.add("p99_ms", p99);
    stat.add("budget_ms", budget_ms_);
    if (p99 > budget_ms_) {
      stat.summary(diagnostic_msgs::msg::DiagnosticStatus::WARN, "p99 processing time over budget");
    } else {
      stat.summary(diagnostic_msgs::msg::DiagnosticStatus::OK, "within budget");
    }
  }

  std::unique_ptr<op_core::GroundSegmentation> algo_;
  rclcpp_lifecycle::LifecyclePublisher<PointCloud2>::SharedPtr obstacle_pub_, ground_pub_;
  rclcpp::Subscription<PointCloud2>::SharedPtr sub_;
  std::unique_ptr<diagnostic_updater::Updater> diagnostics_;
  TimingStats timing_;
  double budget_ms_ = 30.0;
};

}  // namespace op_nodes
