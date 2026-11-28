// GPU kernel tests against simple CPU references. Skipped when no GPU is visible.
#include <gtest/gtest.h>

#include <cmath>
#include <vector>

#include "op_gpu/kernels.hpp"

namespace {
bool have_gpu() {
  int n = 0;
  return cudaGetDeviceCount(&n) == cudaSuccess && n > 0;
}
}  // namespace

TEST(Kernels, PreprocessIdentitySizeNormalises) {
  if (!have_gpu()) GTEST_SKIP() << "no GPU";
  const int w = 4, h = 2;
  std::vector<uint8_t> img(w * h * 3);
  for (size_t i = 0; i < img.size(); ++i) img[i] = static_cast<uint8_t>(i * 7);
  uint8_t* d_img;
  float* d_out;
  cudaMalloc(&d_img, img.size());
  cudaMalloc(&d_out, 3 * w * h * sizeof(float));
  cudaMemcpy(d_img, img.data(), img.size(), cudaMemcpyHostToDevice);
  op_gpu::preprocess_bgr8(d_img, w, h, w * 3, d_out, w, h, nullptr);
  std::vector<float> out(3 * w * h);
  cudaMemcpy(out.data(), d_out, out.size() * sizeof(float), cudaMemcpyDeviceToHost);
  const float mean[3] = {0.485f, 0.456f, 0.406f}, sd[3] = {0.229f, 0.224f, 0.225f};
  for (int y = 0; y < h; ++y)
    for (int x = 0; x < w; ++x)
      for (int c = 0; c < 3; ++c) {  // same size: exact copy, BGR -> RGB, normalised
        const float v = img[(y * w + x) * 3 + (2 - c)];
        EXPECT_NEAR(out[c * w * h + y * w + x], (v / 255.f - mean[c]) / sd[c], 1e-5f);
      }
  cudaFree(d_img);
  cudaFree(d_out);
}

TEST(Kernels, ResizeClassesNearestAndSum) {
  if (!have_gpu()) GTEST_SKIP() << "no GPU";
  const std::vector<int32_t> src{1, 2, 3, 4};  // 2x2
  int32_t* d_src;
  uint8_t* d_dst;
  cudaMalloc(&d_src, 4 * sizeof(int32_t));
  cudaMalloc(&d_dst, 16);
  cudaMemcpy(d_src, src.data(), 4 * sizeof(int32_t), cudaMemcpyHostToDevice);
  op_gpu::resize_classes(d_src, 2, 2, d_dst, 4, 4, nullptr);
  std::vector<uint8_t> dst(16);
  cudaMemcpy(dst.data(), d_dst, 16, cudaMemcpyDeviceToHost);
  const std::vector<uint8_t> ref{1, 1, 2, 2, 1, 1, 2, 2, 3, 3, 4, 4, 3, 3, 4, 4};
  EXPECT_EQ(dst, ref);

  std::vector<float> ones(100000, 0.5f);
  float *d_v, *d_sum, sum = 0;
  cudaMalloc(&d_v, ones.size() * sizeof(float));
  cudaMalloc(&d_sum, sizeof(float));
  cudaMemcpy(d_v, ones.data(), ones.size() * sizeof(float), cudaMemcpyHostToDevice);
  cudaMemset(d_sum, 0, sizeof(float));
  op_gpu::accumulate_sum(d_v, ones.size(), d_sum, nullptr);
  cudaMemcpy(&sum, d_sum, sizeof(float), cudaMemcpyDeviceToHost);
  EXPECT_NEAR(sum, 50000.f, 1.f);
  cudaFree(d_src);
  cudaFree(d_dst);
  cudaFree(d_v);
  cudaFree(d_sum);
}
