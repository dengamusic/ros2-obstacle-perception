#include "op_gpu/trt_segmenter.hpp"

#include <NvInfer.h>

#include <fstream>
#include <iostream>
#include <stdexcept>

#include "op_gpu/kernels.hpp"

namespace op_gpu {
namespace {

void check(cudaError_t e, const char* what) {
  if (e != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
}

class Logger : public nvinfer1::ILogger {
 public:
  void log(Severity severity, const char* msg) noexcept override {
    if (severity <= Severity::kWARNING) std::cerr << "[TensorRT] " << msg << "\n";
  }
};
Logger g_logger;

}  // namespace

TrtSegmenter::TrtSegmenter(const std::string& engine_path) {
  std::ifstream f(engine_path, std::ios::binary | std::ios::ate);
  if (!f) throw std::runtime_error("cannot open engine " + engine_path);
  std::vector<char> blob(static_cast<size_t>(f.tellg()));
  f.seekg(0);
  f.read(blob.data(), static_cast<std::streamsize>(blob.size()));

  runtime_.reset(nvinfer1::createInferRuntime(g_logger));
  engine_.reset(runtime_->deserializeCudaEngine(blob.data(), blob.size()));
  if (!engine_)
    throw std::runtime_error("cannot deserialize engine " + engine_path + " (TensorRT version / GPU mismatch?)");
  context_.reset(engine_->createExecutionContext());

  const nvinfer1::Dims in = engine_->getTensorShape("image");
  const nvinfer1::Dims out = engine_->getTensorShape("classes");
  if (in.nbDims != 4 || in.d[0] != 1 || in.d[1] != 3 || out.nbDims != 3 ||
      engine_->getTensorDataType("classes") != nvinfer1::DataType::kINT32 ||
      engine_->getTensorDataType("score") != nvinfer1::DataType::kFLOAT) {
    throw std::runtime_error("engine I/O does not match export_segformer.py (image [1,3,H,W] -> classes, score)");
  }
  in_h_ = static_cast<int>(in.d[2]);
  in_w_ = static_cast<int>(in.d[3]);
  const size_t pixels = static_cast<size_t>(in_w_) * static_cast<size_t>(in_h_);

  check(cudaStreamCreate(&stream_), "cudaStreamCreate");
  for (auto& e : ev_) check(cudaEventCreate(&e), "cudaEventCreate");
  check(cudaMalloc(&d_input_, 3 * pixels * sizeof(float)), "cudaMalloc input");
  check(cudaMalloc(&d_classes_, pixels * sizeof(int32_t)), "cudaMalloc classes");
  check(cudaMalloc(&d_score_, pixels * sizeof(float)), "cudaMalloc score");
  check(cudaMalloc(&d_score_sum_, sizeof(float)), "cudaMalloc score_sum");
  context_->setTensorAddress("image", d_input_);
  context_->setTensorAddress("classes", d_classes_);
  context_->setTensorAddress("score", d_score_);
}

TrtSegmenter::~TrtSegmenter() {
  if (stream_) cudaStreamSynchronize(stream_);
  context_.reset();
  engine_.reset();
  runtime_.reset();
  for (void* p : {static_cast<void*>(d_input_), static_cast<void*>(d_classes_), static_cast<void*>(d_score_),
                  static_cast<void*>(d_score_sum_), static_cast<void*>(d_image_), static_cast<void*>(d_mask_)}) {
    if (p) cudaFree(p);
  }
  for (auto& e : ev_)
    if (e) cudaEventDestroy(e);
  if (stream_) cudaStreamDestroy(stream_);
}

void TrtSegmenter::ensure_image_buffers(size_t image_bytes, size_t mask_pixels) {
  if (image_bytes > image_capacity_) {
    if (d_image_) cudaFree(d_image_);
    check(cudaMalloc(&d_image_, image_bytes), "cudaMalloc image");
    image_capacity_ = image_bytes;
  }
  if (mask_pixels > mask_capacity_) {
    if (d_mask_) cudaFree(d_mask_);
    check(cudaMalloc(&d_mask_, mask_pixels), "cudaMalloc mask");
    mask_capacity_ = mask_pixels;
  }
}

std::vector<uint8_t> TrtSegmenter::segment(const uint8_t* bgr, int width, int height, int step, float* mean_score,
                                           SegmentationTiming* timing) {
  if (width <= 0 || height <= 0 || step < 3 * width) throw std::invalid_argument("bad image geometry");
  const size_t bytes = static_cast<size_t>(step) * static_cast<size_t>(height);
  const size_t mask_pixels = static_cast<size_t>(width) * static_cast<size_t>(height);
  ensure_image_buffers(bytes, mask_pixels);

  cudaEventRecord(ev_[0], stream_);
  check(cudaMemcpyAsync(d_image_, bgr, bytes, cudaMemcpyHostToDevice, stream_), "upload");
  cudaEventRecord(ev_[1], stream_);
  preprocess_bgr8(d_image_, width, height, step, d_input_, in_w_, in_h_, stream_);
  cudaEventRecord(ev_[2], stream_);
  if (!context_->enqueueV3(stream_)) throw std::runtime_error("TensorRT enqueue failed");
  cudaEventRecord(ev_[3], stream_);
  resize_classes(d_classes_, in_w_, in_h_, d_mask_, width, height, stream_);
  check(cudaMemsetAsync(d_score_sum_, 0, sizeof(float), stream_), "memset");
  accumulate_sum(d_score_, static_cast<size_t>(in_w_) * static_cast<size_t>(in_h_), d_score_sum_, stream_);
  std::vector<uint8_t> mask(mask_pixels);
  float score_sum = 0.f;
  check(cudaMemcpyAsync(mask.data(), d_mask_, mask_pixels, cudaMemcpyDeviceToHost, stream_), "download");
  check(cudaMemcpyAsync(&score_sum, d_score_sum_, sizeof(float), cudaMemcpyDeviceToHost, stream_), "download");
  cudaEventRecord(ev_[4], stream_);
  check(cudaStreamSynchronize(stream_), "sync");
  check(cudaGetLastError(), "kernel");

  if (mean_score) *mean_score = score_sum / static_cast<float>(in_w_ * in_h_);
  if (timing) {
    cudaEventElapsedTime(&timing->upload_ms, ev_[0], ev_[1]);
    cudaEventElapsedTime(&timing->preprocess_ms, ev_[1], ev_[2]);
    cudaEventElapsedTime(&timing->inference_ms, ev_[2], ev_[3]);
    cudaEventElapsedTime(&timing->postprocess_ms, ev_[3], ev_[4]);
    cudaEventElapsedTime(&timing->total_ms, ev_[0], ev_[4]);
  }
  return mask;
}

}  // namespace op_gpu
