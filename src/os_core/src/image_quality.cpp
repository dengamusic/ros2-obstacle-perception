#include "os_core/image_quality.hpp"

#include <vector>

namespace os_core {

ImageQuality image_quality(const uint8_t* bgr, int width, int height, int row_step, int step) {
  ImageQuality q;
  const int w = width / step, h = height / step;
  if (w < 3 || h < 3 || bgr == nullptr) return q;
  std::vector<float> grey(static_cast<size_t>(w) * static_cast<size_t>(h));
  double sum = 0.0;
  for (int y = 0; y < h; ++y) {
    const uint8_t* row = bgr + static_cast<size_t>(y * step) * static_cast<size_t>(row_step);
    for (int x = 0; x < w; ++x) {
      const uint8_t* p = row + 3 * x * step;
      const float g = 0.114f * p[0] + 0.587f * p[1] + 0.299f * p[2];  // BGR -> luma
      grey[static_cast<size_t>(y) * static_cast<size_t>(w) + static_cast<size_t>(x)] = g;
      sum += g;
    }
  }
  q.brightness = static_cast<float>(sum / static_cast<double>(w * h));
  double s = 0.0, s2 = 0.0;
  for (int y = 1; y < h - 1; ++y) {
    for (int x = 1; x < w - 1; ++x) {
      const size_t i = static_cast<size_t>(y) * static_cast<size_t>(w) + static_cast<size_t>(x);
      const double lap = grey[i - 1] + grey[i + 1] + grey[i - static_cast<size_t>(w)] +
                         grey[i + static_cast<size_t>(w)] - 4.0 * grey[i];
      s += lap;
      s2 += lap * lap;
    }
  }
  const double n = static_cast<double>((w - 2) * (h - 2));
  q.sharpness = static_cast<float>(s2 / n - (s / n) * (s / n));
  return q;
}

}  // namespace os_core
