#include <gtest/gtest.h>

#include <cmath>
#include <limits>
#include <random>
#include <stdexcept>

#include "os_core/ground_segmentation.hpp"
#include "synthetic.hpp"

using os_core::GroundParams;
using os_core::GroundSegmentation;
using os_core::test::make_scene;

namespace {

// Fraction of truly-ground points labelled ground, and of object points labelled obstacle.
std::pair<double, double> rates(const os_core::test::Scene& s, const os_core::GroundResult& r) {
  size_t g = 0, g_ok = 0, o = 0, o_ok = 0;
  for (size_t i = 0; i < s.cloud.size(); ++i) {
    if (r.label[i] == os_core::kIgnored) continue;
    if (s.truth[i] < 0) {
      ++g;
      g_ok += r.label[i] == os_core::kGround;
    } else {
      ++o;
      o_ok += r.label[i] == os_core::kObstacle;
    }
  }
  return {static_cast<double>(g_ok) / static_cast<double>(g), static_cast<double>(o_ok) / static_cast<double>(o)};
}

}  // namespace

TEST(GroundSegmentation, FlatGroundWithCars) {  // REQ-FUNC-01
  const auto scene = make_scene({{10.f, 3.f, 4.5f, 1.8f, 1.5f, 0.3f}, {-20.f, -6.f, 4.5f, 1.8f, 1.5f, 1.2f}});
  const auto r = GroundSegmentation(GroundParams{}).segment(scene.cloud);
  const auto [ground_recall, obstacle_recall] = rates(scene, r);
  EXPECT_GT(ground_recall, 0.99);
  EXPECT_GT(obstacle_recall, 0.99);
}

TEST(GroundSegmentation, SlopedRoad) {  // 5 % grade: the planes must follow it, not a fixed height
  const auto scene = make_scene({{15.f, 0.f, 4.5f, 1.8f, 1.5f, 0.f}}, 1.73f, 0.05f);
  const auto r = GroundSegmentation(GroundParams{}).segment(scene.cloud);
  const auto [ground_recall, obstacle_recall] = rates(scene, r);
  EXPECT_GT(ground_recall, 0.98);
  EXPECT_GT(obstacle_recall, 0.98);
}

TEST(GroundSegmentation, HeightIsAboveLocalPlane) {
  const auto scene = make_scene({{10.f, 0.f, 4.f, 2.f, 1.5f, 0.f}});
  const auto r = GroundSegmentation(GroundParams{}).segment(scene.cloud);
  for (size_t i = 0; i < scene.cloud.size(); ++i) {
    if (scene.truth[i] < 0 && r.label[i] != os_core::kIgnored) {
      EXPECT_NEAR(r.height[i], 0.f, 0.05f);
    }
  }
}

TEST(GroundSegmentation, EgoVehicleAndFarPointsIgnored) {
  os_core::Cloud c{{1.f, 0.f, -1.7f, 0.f}, {100.f, 0.f, -1.7f, 0.f}};
  const auto r = GroundSegmentation(GroundParams{}).segment(c);
  EXPECT_EQ(r.label[0], os_core::kIgnored);
  EXPECT_EQ(r.label[1], os_core::kIgnored);
}

TEST(GroundSegmentation, EmptyAndNanInputs) {  // robustness: no crash, nothing labelled
  EXPECT_TRUE(GroundSegmentation(GroundParams{}).segment({}).label.empty());
  const float nan = std::numeric_limits<float>::quiet_NaN();
  const auto r = GroundSegmentation(GroundParams{}).segment({{nan, nan, nan, 0.f}});
  EXPECT_EQ(r.label[0], os_core::kIgnored);
}

TEST(GroundSegmentation, RejectsInconsistentZones) {
  GroundParams p;
  p.zone_rings = {2, 4};
  EXPECT_THROW(GroundSegmentation{p}, std::invalid_argument);
}

TEST(GroundSegmentation, SingleRingBinsAreNotTilted) {
  // Far away a spinning LiDAR leaves one ring arc per bin: nearly collinear points that fit a plane tilted
  // around the arc. Such fits must be rejected (inherit the inner plane), not accepted as ground.
  std::mt19937 rng(1);
  std::normal_distribution<float> noise(0.f, 0.01f);  // 1 cm range noise: enough to tilt a single-arc fit
  os_core::Cloud c;
  for (float elev_deg = -24.f; elev_deg < -1.f; elev_deg += 0.4f) {
    const float r = 1.73f / std::tan(-elev_deg * 3.14159265f / 180.f);
    if (r > 70.f) continue;
    for (float az = 0.f; az < 360.f; az += 0.4f) {
      const float a = az * 3.14159265f / 180.f;
      c.push_back({r * std::cos(a), r * std::sin(a), -1.73f + noise(rng), 0.f});
    }
  }
  const auto r = GroundSegmentation(GroundParams{}).segment(c);
  size_t ground = 0, scored = 0;
  for (size_t i = 0; i < c.size(); ++i) {
    if (r.label[i] == os_core::kIgnored) continue;
    ++scored;
    ground += r.label[i] == os_core::kGround;
  }
  EXPECT_GT(static_cast<double>(ground) / static_cast<double>(scored), 0.999);
}
