// Image-quality statistics for the health monitor's thresholds: for every image in a folder (at a stride),
// prints brightness and sharpness of the clean frame and of synthetic degradations of it:
//   blur_<s>  Gaussian blur, sigma s px (defocus / motion blur / water on the lens)
//   dark_<f>  brightness scaled by f (under-exposure, tunnel); dark_0 = blackout
// Output CSV on stdout: frame,variant,brightness,sharpness
#include <filesystem>
#include <iostream>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

#include "os_core/image_quality.hpp"

namespace fs = std::filesystem;

int main(int argc, char** argv) {
  if (argc < 2) {
    std::cerr << "image_quality_offline IMAGE_DIR [stride]\n";
    return 2;
  }
  const int stride = argc > 2 ? std::stoi(argv[2]) : 1;
  std::vector<fs::path> images;
  for (const auto& e : fs::directory_iterator(argv[1]))
    if (e.path().extension() == ".png") images.push_back(e.path());
  std::sort(images.begin(), images.end());
  std::cout << "frame,variant,brightness,sharpness\n";
  auto emit = [](size_t f, const std::string& v, const cv::Mat& m) {
    const auto q = os_core::image_quality(m.data, m.cols, m.rows, static_cast<int>(m.step));
    std::cout << f << ',' << v << ',' << q.brightness << ',' << q.sharpness << '\n';
  };
  for (size_t f = 0; f < images.size(); f += static_cast<size_t>(stride)) {
    const cv::Mat img = cv::imread(images[f].string(), cv::IMREAD_COLOR);
    emit(f, "clean", img);
    for (double s : {1.0, 2.0, 4.0}) {
      cv::Mat b;
      cv::GaussianBlur(img, b, cv::Size(0, 0), s);
      emit(f, "blur_" + std::to_string(static_cast<int>(s)), b);
    }
    for (double k : {0.0, 0.1, 0.3}) {
      cv::Mat d;
      img.convertTo(d, -1, k, 0);
      emit(f, "dark_" + std::to_string(k).substr(0, 3), d);
    }
  }
  return 0;
}
