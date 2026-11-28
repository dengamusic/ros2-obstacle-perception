#include <gtest/gtest.h>

#include "os_core/painting.hpp"

namespace {

// Camera looking along +x of the cloud frame (x forward, y left, z up -> optical x right, y down, z forward),
// f = 100 px, principal point (50, 25), image 100 x 50.
os_core::Projection camera() {
  // rows: u = 100 * (-y) + 50 * x ; v = 100 * (-z) + 25 * x ; w = x
  return {50, -100, 0, 0, 25, 0, -100, 0, 1, 0, 0, 0};
}

}  // namespace

TEST(Painting, ProjectsAndSamples) {  // REQ-FUNC-05
  std::vector<uint8_t> mask(100 * 50, 0);
  mask[25 * 100 + 50] = 7;  // principal point
  const os_core::ClassMask m{100, 50, mask.data()};
  const os_core::Cloud c{{10, 0, 0, 0},      // centre -> 7
                         {10, 0.2f, 0, 0},   // left of centre -> 0
                         {-10, 0, 0, 0},     // behind the camera
                         {10, 100, 0, 0}};   // outside the image
  const auto p = os_core::paint(c, camera(), m);
  EXPECT_EQ(p[0], 7);
  EXPECT_EQ(p[1], 0);
  EXPECT_EQ(p[2], os_core::kUnpainted);
  EXPECT_EQ(p[3], os_core::kUnpainted);
}

TEST(Painting, NoMaskPaintsNothing) {
  const auto p = os_core::paint({{10, 0, 0, 0}}, camera(), {});
  EXPECT_EQ(p[0], os_core::kUnpainted);
}

TEST(Painting, VoteUsesGroupsAndThreshold) {
  std::array<uint8_t, 256> group;
  group.fill(os_core::kUnpainted);
  group[12] = 1;  // rider -> cyclist
  group[18] = 1;  // bicycle -> cyclist
  group[11] = 2;  // person
  const std::vector<uint8_t> painted{12, 18, 18, 11, 11, 0, os_core::kUnpainted};
  const auto v = os_core::vote(painted, {0, 1, 2, 3, 4, 5, 6}, group, 3);
  EXPECT_EQ(v.cls, 1);
  EXPECT_EQ(v.painted, 5u);  // class 0 and the unpainted point do not vote
  EXPECT_FLOAT_EQ(v.fraction, 0.6f);
  EXPECT_EQ(os_core::vote(painted, {3, 4}, group, 3).cls, os_core::kUnpainted);  // too few votes
}

TEST(Painting, SizeRule) {
  auto box = [](float l, float w, float h) {
    os_core::Box b;
    b.length = l;
    b.width = w;
    b.height = h;
    return b;
  };
  EXPECT_EQ(os_core::size_rule_group(box(4.5f, 1.8f, 1.5f)), os_core::kVehicle);
  EXPECT_EQ(os_core::size_rule_group(box(0.6f, 0.5f, 1.7f)), os_core::kPedestrian);
  EXPECT_EQ(os_core::size_rule_group(box(1.8f, 0.6f, 1.6f)), os_core::kTwoWheeler);
  EXPECT_EQ(os_core::size_rule_group(box(20.f, 0.3f, 2.f)), os_core::kBackground);  // a wall
}
