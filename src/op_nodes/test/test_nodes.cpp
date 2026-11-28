// Node-level tests: the two lifecycle components wired through real topics in one process.
#include <gtest/gtest.h>

#include <chrono>
#include <cmath>
#include <lifecycle_msgs/msg/state.hpp>
#include <rclcpp/rclcpp.hpp>

#include "op_nodes/cloud_conversions.hpp"
#include "op_nodes/cluster_detector_node.hpp"
#include "op_nodes/ground_segmentation_node.hpp"

using autoware_perception_msgs::msg::DetectedObjects;
using lifecycle_msgs::msg::State;
using namespace std::chrono_literals;

namespace {

// Flat ground (z = -1.73) from 3 m to 30 m plus two car-sized boxes standing on it.
sensor_msgs::msg::PointCloud2 scene() {
  op_core::Cloud c;
  for (float x = -30.f; x <= 30.f; x += 0.3f)
    for (float y = -30.f; y <= 30.f; y += 0.3f)
      if (std::hypot(x, y) > 3.f && std::hypot(x, y) < 30.f) c.push_back({x, y, -1.73f, 0.f});
  for (float cx : {10.f, -12.f}) {  // closed boxes 4.4 x 1.8 x 1.4 m (sides, ends, roof)
    for (float z = -1.4f; z <= 0.f; z += 0.1f) {
      for (float u = -2.2f; u <= 2.2f; u += 0.1f)
        for (float v : {-0.9f, 0.9f}) c.push_back({cx + u, v + 4.f, z, 0.f});
      for (float v = -0.9f; v <= 0.9f; v += 0.1f)
        for (float u : {-2.2f, 2.2f}) c.push_back({cx + u, v + 4.f, z, 0.f});
    }
    for (float u = -2.2f; u <= 2.2f; u += 0.1f)
      for (float v = -0.9f; v <= 0.9f; v += 0.1f) c.push_back({cx + u, v + 4.f, 0.f, 0.f});
  }
  std::vector<uint32_t> all(c.size());
  for (uint32_t i = 0; i < c.size(); ++i) all[i] = i;
  std_msgs::msg::Header h;
  h.frame_id = "velodyne";
  return op_nodes::to_msg(c, all, {}, h);
}

rclcpp::NodeOptions remapped() {
  // Wire ground -> cluster and expose the input / output on test topics.
  return rclcpp::NodeOptions().arguments({"--ros-args", "-r", "ground_segmentation:~/input/points:=/test/points", "-r",
                                          "ground_segmentation:~/output/obstacle_points:=/test/obstacles", "-r",
                                          "cluster_detector:~/input/obstacle_points:=/test/obstacles", "-r",
                                          "cluster_detector:~/output/objects:=/test/objects"});
}

}  // namespace

class NodesTest : public ::testing::Test {
 protected:
  static void SetUpTestSuite() { rclcpp::init(0, nullptr); }
  static void TearDownTestSuite() { rclcpp::shutdown(); }

  void SetUp() override {
    ground = std::make_shared<op_nodes::GroundSegmentationNode>(remapped());
    cluster = std::make_shared<op_nodes::ClusterDetectorNode>(remapped());
    probe = std::make_shared<rclcpp::Node>("probe");
    pub = probe->create_publisher<sensor_msgs::msg::PointCloud2>("/test/points", rclcpp::SensorDataQoS());
    sub = probe->create_subscription<DetectedObjects>("/test/objects", 10,
                                                      [this](DetectedObjects::SharedPtr m) { received.push_back(*m); });
    exec.add_node(ground->get_node_base_interface());
    exec.add_node(cluster->get_node_base_interface());
    exec.add_node(probe);
  }

  // Publish one scan and spin until objects arrive or the timeout passes.
  void send_and_wait(std::chrono::milliseconds timeout = 3s) {
    const auto deadline = std::chrono::steady_clock::now() + timeout;
    const size_t before = received.size();
    // Discovery between nodes in one process can take a few spins.
    while (std::chrono::steady_clock::now() < deadline && received.size() == before) {
      pub->publish(scene());
      exec.spin_some(50ms);
      std::this_thread::sleep_for(20ms);
      exec.spin_some(50ms);
    }
  }

  rclcpp::executors::SingleThreadedExecutor exec;
  std::shared_ptr<op_nodes::GroundSegmentationNode> ground;
  std::shared_ptr<op_nodes::ClusterDetectorNode> cluster;
  rclcpp::Node::SharedPtr probe;
  rclcpp::Publisher<sensor_msgs::msg::PointCloud2>::SharedPtr pub;
  rclcpp::Subscription<DetectedObjects>::SharedPtr sub;
  std::vector<DetectedObjects> received;
};

TEST_F(NodesTest, ActivePipelineDetectsTwoCars) {
  ASSERT_EQ(ground->configure().id(), State::PRIMARY_STATE_INACTIVE);
  ASSERT_EQ(cluster->configure().id(), State::PRIMARY_STATE_INACTIVE);
  ASSERT_EQ(ground->activate().id(), State::PRIMARY_STATE_ACTIVE);
  ASSERT_EQ(cluster->activate().id(), State::PRIMARY_STATE_ACTIVE);
  send_and_wait();
  ASSERT_FALSE(received.empty());
  const auto& objs = received.back();
  EXPECT_EQ(objs.header.frame_id, "velodyne");
  ASSERT_EQ(objs.objects.size(), 2u);
  for (const auto& o : objs.objects) {
    EXPECT_NEAR(o.shape.dimensions.x, 4.4, 0.15);
    EXPECT_NEAR(o.shape.dimensions.y, 1.8, 0.15);
  }
}

TEST_F(NodesTest, InactiveNodesPublishNothing) {
  ASSERT_EQ(ground->configure().id(), State::PRIMARY_STATE_INACTIVE);
  ASSERT_EQ(cluster->configure().id(), State::PRIMARY_STATE_INACTIVE);
  send_and_wait(1s);
  EXPECT_TRUE(received.empty());
}

TEST_F(NodesTest, InvalidParametersFailConfigure) {
  // zone_rings no longer matches zone_edges: the core library rejects it, configure must fail cleanly.
  ground->set_parameter(rclcpp::Parameter("zone_rings", std::vector<int64_t>{2, 4}));
  EXPECT_EQ(ground->configure().id(), State::PRIMARY_STATE_UNCONFIGURED);
}

TEST_F(NodesTest, OutOfRangeParameterRejected) {
  const auto r = cluster->set_parameter(rclcpp::Parameter("tolerance_min", -1.0));
  EXPECT_FALSE(r.successful);
}
