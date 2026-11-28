#include "op_gpu/kernels.hpp"

namespace op_gpu {
namespace {

__constant__ float kMean[3] = {0.485f, 0.456f, 0.406f};  // ImageNet statistics, RGB order
__constant__ float kStd[3] = {0.229f, 0.224f, 0.225f};

__global__ void preprocess_kernel(const uint8_t* src, int sw, int sh, int step, float* dst, int dw, int dh) {
  const int x = blockIdx.x * blockDim.x + threadIdx.x;
  const int y = blockIdx.y * blockDim.y + threadIdx.y;
  if (x >= dw || y >= dh) return;
  const float fx = fmaxf((x + 0.5f) * sw / dw - 0.5f, 0.f);
  const float fy = fmaxf((y + 0.5f) * sh / dh - 0.5f, 0.f);
  const int x0 = min(static_cast<int>(fx), sw - 1), y0 = min(static_cast<int>(fy), sh - 1);
  const int x1 = min(x0 + 1, sw - 1), y1 = min(y0 + 1, sh - 1);
  const float ax = fx - x0, ay = fy - y0;
  const size_t plane = static_cast<size_t>(dw) * dh;
  for (int c = 0; c < 3; ++c) {
    const int sc = 2 - c;  // BGR -> RGB
    const float v00 = src[y0 * step + x0 * 3 + sc], v01 = src[y0 * step + x1 * 3 + sc];
    const float v10 = src[y1 * step + x0 * 3 + sc], v11 = src[y1 * step + x1 * 3 + sc];
    const float v = (1 - ay) * ((1 - ax) * v00 + ax * v01) + ay * ((1 - ax) * v10 + ax * v11);
    dst[c * plane + static_cast<size_t>(y) * dw + x] = (v / 255.f - kMean[c]) / kStd[c];
  }
}

__global__ void resize_classes_kernel(const int32_t* src, int sw, int sh, uint8_t* dst, int dw, int dh) {
  const int x = blockIdx.x * blockDim.x + threadIdx.x;
  const int y = blockIdx.y * blockDim.y + threadIdx.y;
  if (x >= dw || y >= dh) return;
  const int sx = min(static_cast<int>((x + 0.5f) * sw / dw), sw - 1);
  const int sy = min(static_cast<int>((y + 0.5f) * sh / dh), sh - 1);
  dst[static_cast<size_t>(y) * dw + x] = static_cast<uint8_t>(src[static_cast<size_t>(sy) * sw + sx]);
}

__global__ void sum_kernel(const float* src, size_t n, float* sum) {
  __shared__ float partial[256];
  float acc = 0.f;
  for (size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += static_cast<size_t>(gridDim.x) * blockDim.x) {
    acc += src[i];
  }
  partial[threadIdx.x] = acc;
  __syncthreads();
  for (unsigned s = blockDim.x / 2; s > 0; s >>= 1) {
    if (threadIdx.x < s) partial[threadIdx.x] += partial[threadIdx.x + s];
    __syncthreads();
  }
  if (threadIdx.x == 0) atomicAdd(sum, partial[0]);
}

dim3 grid_for(int w, int h, dim3 block) {
  return dim3((w + block.x - 1) / block.x, (h + block.y - 1) / block.y);
}

}  // namespace

void preprocess_bgr8(const uint8_t* src, int src_w, int src_h, int src_step, float* dst, int dst_w, int dst_h,
                     cudaStream_t stream) {
  const dim3 block(32, 8);
  preprocess_kernel<<<grid_for(dst_w, dst_h, block), block, 0, stream>>>(src, src_w, src_h, src_step, dst, dst_w,
                                                                         dst_h);
}

void resize_classes(const int32_t* src, int src_w, int src_h, uint8_t* dst, int dst_w, int dst_h, cudaStream_t stream) {
  const dim3 block(32, 8);
  resize_classes_kernel<<<grid_for(dst_w, dst_h, block), block, 0, stream>>>(src, src_w, src_h, dst, dst_w, dst_h);
}

void accumulate_sum(const float* src, size_t n, float* sum, cudaStream_t stream) {
  sum_kernel<<<128, 256, 0, stream>>>(src, n, sum);
}

}  // namespace op_gpu
