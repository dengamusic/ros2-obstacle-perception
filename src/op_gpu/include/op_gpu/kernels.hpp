// CUDA kernels around the segmentation engine: the image is resized and normalised on the GPU, so the only
// host<->device copies are the 8-bit image in and the 8-bit class mask out.
#pragma once

#include <cuda_runtime.h>

#include <cstdint>

namespace op_gpu {

// BGR8 image (row pitch `src_step` bytes) -> float32 CHW RGB tensor of size dst_w x dst_h, bilinear
// (pixel-centre aligned, as torch's align_corners=False) and normalised: (v / 255 - mean) / std.
void preprocess_bgr8(const uint8_t* src, int src_w, int src_h, int src_step, float* dst, int dst_w, int dst_h,
                     cudaStream_t stream);

// int32 class map (src_w x src_h) -> uint8 class map (dst_w x dst_h), nearest neighbour, pixel-centre aligned.
void resize_classes(const int32_t* src, int src_w, int src_h, uint8_t* dst, int dst_w, int dst_h, cudaStream_t stream);

// *sum += sum of src[0..n) (sum must be zeroed by the caller).
void accumulate_sum(const float* src, size_t n, float* sum, cudaStream_t stream);

}  // namespace op_gpu
