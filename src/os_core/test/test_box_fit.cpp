#include <gtest/gtest.h>

#include <cmath>
#include <numeric>

#include "os_core/box_fit.hpp"

namespace {

constexpr float kPi = 3.14159265359f;

// Only the two faces a sensor at the origin would see (an L), like a real scan of a car.
os_core::Cloud l_shape(float cx, float cy, float length, float width, float yaw) {
  os_core::Cloud c;
  const float co = std::cos(yaw), s = std::sin(yaw);
  for (float z = -1.4f; z <= 0.f; z += 0.2f) {
    for (float u = -length / 2; u <= length / 2 + 1e-4f; u += 0.05f) {
      const float v = -width / 2;  // near long side
      c.push_back({cx + co * u - s * v, cy + s * u + co * v, z, 0.f});
    }
    for (float v = -width / 2; v <= width / 2 + 1e-4f; v += 0.05f) {
      const float u = -length / 2;  // near short side
      c.push_back({cx + co * u - s * v, cy + s * u + co * v, z, 0.f});
    }
  }
  return c;
}

float angle_diff(float a, float b) {  // modulo pi: a box has no front
  float d = std::fmod(std::fabs(a - b), kPi);
  return std::min(d, kPi - d);
}

}  // namespace

class BoxFitHeading : public ::testing::TestWithParam<float> {};

TEST_P(BoxFitHeading, RecoversLShape) {  // REQ-FUNC-03
  const float yaw = GetParam();
  const auto c = l_shape(12.f, 4.f, 4.5f, 1.8f, yaw);
  std::vector<uint32_t> idx(c.size());
  std::iota(idx.begin(), idx.end(), 0u);
  const auto b = os_core::fit_box(c, idx);
  EXPECT_LT(angle_diff(b.yaw, yaw), 2.f * kPi / 180.f);
  EXPECT_NEAR(b.length, 4.5f, 0.1f);
  EXPECT_NEAR(b.width, 1.8f, 0.1f);
  EXPECT_NEAR(b.cx, 12.f, 0.1f);
  EXPECT_NEAR(b.cy, 4.f, 0.1f);
  EXPECT_NEAR(b.height, 1.4f, 0.21f);
}

INSTANTIATE_TEST_SUITE_P(Headings, BoxFitHeading, ::testing::Values(0.f, 0.3f, 0.79f, 1.2f, -0.5f, 1.57f));

TEST(BoxFit, EmptyAndSinglePoint) {
  os_core::Cloud c{{1.f, 2.f, 3.f, 0.f}};
  EXPECT_FLOAT_EQ(os_core::fit_box(c, {}).length, 0.f);
  const auto b = os_core::fit_box(c, {0});
  EXPECT_FLOAT_EQ(b.cx, 1.f);
  EXPECT_FLOAT_EQ(b.length, 0.f);
}
