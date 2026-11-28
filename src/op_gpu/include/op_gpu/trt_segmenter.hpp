// Semantic segmentation with a TensorRT engine built from models/export_segformer.py (input `image`
// float32 [1,3,H,W]; outputs `classes` int32 [1,H,W], `score` float32 [1,H,W]). No ROS.
#pragma once

#include <cuda_runtime.h>

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace nvinfer1 {
class IRuntime;
class ICudaEngine;
class IExecutionContext;
}  // namespace nvinfer1

namespace op_gpu {

struct SegmentationTiming {
  float upload_ms = 0, preprocess_ms = 0, inference_ms = 0, postprocess_ms = 0, total_ms = 0;  // CUDA events
};

class TrtSegmenter {
 public:
  explicit TrtSegmenter(const std::string& engine_path);
  ~TrtSegmenter();
  TrtSegmenter(const TrtSegmenter&) = delete;
  TrtSegmenter& operator=(const TrtSegmenter&) = delete;

  // Segments a BGR8 image of any size; returns one class id per pixel at the image's own size, and the mean
  // class score over the image (a cheap image-health signal: it drops on blurred or blacked-out frames).
  std::vector<uint8_t> segment(const uint8_t* bgr, int width, int height, int step, float* mean_score = nullptr,
                               SegmentationTiming* timing = nullptr);

  int input_width() const { return in_w_; }
  int input_height() const { return in_h_; }

 private:
  void ensure_image_buffers(size_t image_bytes, size_t mask_pixels);

  std::unique_ptr<nvinfer1::IRuntime> runtime_;
  std::unique_ptr<nvinfer1::ICudaEngine> engine_;
  std::unique_ptr<nvinfer1::IExecutionContext> context_;
  cudaStream_t stream_ = nullptr;
  cudaEvent_t ev_[5] = {};
  int in_w_ = 0, in_h_ = 0;
  float* d_input_ = nullptr;
  int32_t* d_classes_ = nullptr;
  float* d_score_ = nullptr;
  float* d_score_sum_ = nullptr;
  uint8_t* d_image_ = nullptr;
  uint8_t* d_mask_ = nullptr;
  size_t image_capacity_ = 0, mask_capacity_ = 0;
};

}  // namespace op_gpu
