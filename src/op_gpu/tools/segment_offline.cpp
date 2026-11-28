// Run the segmentation engine over a folder of images and write one 8-bit PNG class map per image
// (Cityscapes train ids, original image size), plus timing.csv. Used for the painting evaluation and to
// compare engine precisions on identical inputs.
#include <filesystem>
#include <fstream>
#include <iostream>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

#include "op_gpu/trt_segmenter.hpp"

namespace fs = std::filesystem;

int main(int argc, char** argv) {
  if (argc < 4) {
    std::cerr << "segment_offline ENGINE IMAGE_DIR OUT_DIR [stride] [first] [last] [degrade]\n"
                 "  degrade: blur:SIGMA | dark:FACTOR  (synthetic camera fault applied before segmentation)\n";
    return 2;
  }
  const int stride = argc > 4 ? std::stoi(argv[4]) : 1;
  const int first = argc > 5 ? std::stoi(argv[5]) : 0;
  std::vector<fs::path> images;
  for (const auto& e : fs::directory_iterator(argv[2])) {
    const auto ext = e.path().extension();
    if (ext == ".png" || ext == ".jpg") images.push_back(e.path());
  }
  std::sort(images.begin(), images.end());
  const std::string degrade = argc > 7 ? argv[7] : "";
  const int n_last = static_cast<int>(images.size()) - 1;
  const int last = argc > 6 && std::stoi(argv[6]) >= 0 ? std::min(std::stoi(argv[6]), n_last) : n_last;  // -1: all
  fs::create_directories(argv[3]);
  op_gpu::TrtSegmenter seg(argv[1]);
  std::ofstream timing(fs::path(argv[3]) / "timing.csv");
  timing << "frame,upload_ms,preprocess_ms,inference_ms,postprocess_ms,total_ms,mean_score\n";
  for (int f = first; f <= last; f += stride) {
    cv::Mat img = cv::imread(images[static_cast<size_t>(f)].string(), cv::IMREAD_COLOR);
    if (img.empty()) throw std::runtime_error("cannot read " + images[static_cast<size_t>(f)].string());
    if (degrade.rfind("blur:", 0) == 0) {
      cv::GaussianBlur(img, img, cv::Size(0, 0), std::stod(degrade.substr(5)));
    } else if (degrade.rfind("dark:", 0) == 0) {
      img.convertTo(img, -1, std::stod(degrade.substr(5)), 0);
    } else if (!degrade.empty()) {
      throw std::invalid_argument("unknown degradation " + degrade);
    }
    float score = 0.f;
    op_gpu::SegmentationTiming t;
    const auto mask = seg.segment(img.data, img.cols, img.rows, static_cast<int>(img.step), &score, &t);
    const cv::Mat m(img.rows, img.cols, CV_8UC1, const_cast<uint8_t*>(mask.data()));
    cv::imwrite((fs::path(argv[3]) / images[static_cast<size_t>(f)].filename().replace_extension(".png")).string(), m);
    timing << f << ',' << t.upload_ms << ',' << t.preprocess_ms << ',' << t.inference_ms << ',' << t.postprocess_ms
           << ',' << t.total_ms << ',' << score << '\n';
  }
  std::cerr << "segmented " << argv[2] << " -> " << argv[3] << "\n";
  return 0;
}
