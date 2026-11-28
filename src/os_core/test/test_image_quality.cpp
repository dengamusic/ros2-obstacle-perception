#include <gtest/gtest.h>

#include <vector>

#include "os_core/image_quality.hpp"

TEST(ImageQuality, BlackFlatAndTexturedImages) {
  const int w = 64, h = 32;
  std::vector<uint8_t> black(w * h * 3, 0), flat(w * h * 3, 128), checker(w * h * 3);
  for (int y = 0; y < h; ++y)
    for (int x = 0; x < w; ++x)
      for (int c = 0; c < 3; ++c) checker[(y * w + x) * 3 + c] = ((x / 2 + y / 2) % 2) ? 255 : 0;
  const auto qb = os_core::image_quality(black.data(), w, h, w * 3);
  const auto qf = os_core::image_quality(flat.data(), w, h, w * 3);
  const auto qc = os_core::image_quality(checker.data(), w, h, w * 3);
  EXPECT_NEAR(qb.brightness, 0.f, 1e-3f);
  EXPECT_NEAR(qf.brightness, 128.f, 0.5f);
  EXPECT_NEAR(qf.sharpness, 0.f, 1e-3f);  // flat image: no edges
  EXPECT_GT(qc.sharpness, 1000.f);        // checkerboard (2 px cells at step 2): maximal edges
}

TEST(ImageQuality, TinyOrNullImage) {
  EXPECT_FLOAT_EQ(os_core::image_quality(nullptr, 100, 100, 300).sharpness, 0.f);
  std::vector<uint8_t> px(3 * 2 * 2, 9);
  EXPECT_FLOAT_EQ(os_core::image_quality(px.data(), 2, 2, 6).brightness, 0.f);
}
