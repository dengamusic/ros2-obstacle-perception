// Cheap per-frame camera health measures for the health monitor (no OpenCV, ~1 ms on a KITTI frame):
//   brightness  mean grey level (0..255) - a blacked-out or covered lens reads near 0
//   sharpness   variance of the 4-neighbour Laplacian - defocus, motion blur, rain on the lens drive it down
// Both are computed on a `step`-times subsampled grey image, which is enough for scene-level statistics.
#pragma once

#include <cstdint>

namespace op_core {

struct ImageQuality {
  float brightness = 0.f;
  float sharpness = 0.f;
};

// BGR8 image, row pitch `row_step` bytes.
ImageQuality image_quality(const uint8_t* bgr, int width, int height, int row_step, int step = 2);

}  // namespace op_core
