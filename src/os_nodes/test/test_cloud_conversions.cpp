#include <gtest/gtest.h>

#include <sensor_msgs/point_cloud2_iterator.hpp>

#include "os_nodes/cloud_conversions.hpp"

TEST(CloudConversions, RoundTripWithChannels) {
  os_core::Cloud c{{1, 2, 3, 0.5f}, {4, 5, 6, 0.25f}, {7, 8, 9, 1}};
  std::vector<uint32_t> sel{0, 2};
  std::vector<float> h{0.1f, 0.3f};
  std::vector<uint32_t> idx{10, 12};
  os_nodes::Channels ch;
  ch.f32 = {{"height", &h}};
  ch.u32 = {{"index", &idx}};
  std_msgs::msg::Header hdr;
  hdr.frame_id = "velodyne";
  const auto msg = os_nodes::to_msg(c, sel, ch, hdr);
  EXPECT_EQ(msg.width, 2u);
  EXPECT_EQ(msg.header.frame_id, "velodyne");
  const auto back = os_nodes::from_msg(msg);
  ASSERT_EQ(back.size(), 2u);
  EXPECT_FLOAT_EQ(back[1].x, 7.f);
  EXPECT_FLOAT_EQ(back[1].intensity, 1.f);
  sensor_msgs::PointCloud2ConstIterator<float> ih(msg, "height");
  sensor_msgs::PointCloud2ConstIterator<uint32_t> ii(msg, "index");
  ++ih;  // second point (operator[] would index fields within one point, not points)
  ++ii;
  EXPECT_FLOAT_EQ(*ih, 0.3f);
  EXPECT_EQ(*ii, 12u);
}

TEST(CloudConversions, MissingXyzThrows) {
  sensor_msgs::msg::PointCloud2 msg;
  EXPECT_THROW(os_nodes::from_msg(msg), std::runtime_error);
}
