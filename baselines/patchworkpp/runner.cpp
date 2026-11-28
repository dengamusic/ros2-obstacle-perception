// Baseline: Patchwork++ (Lee et al., IROS 2022) ground segmentation with its default parameters, run over a
// KITTI sequence IN ORDER (its thresholds adapt over time). Writes the run_offline per-point format with
// ground = -1 and everything else = 0, for frames first..last at the given stride.
#include <patchwork/patchworkpp.h>

#include <chrono>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

namespace fs = std::filesystem;

int main(int argc, char** argv) {
  if (argc < 3) {
    std::cerr << "patchworkpp_runner VELODYNE_DIR OUT_DIR [stride] [first] [last]\n";
    return 2;
  }
  const fs::path in = argv[1], out = argv[2];
  const int stride = argc > 3 ? std::stoi(argv[3]) : 1;
  const int first = argc > 4 ? std::stoi(argv[4]) : 0;
  std::vector<fs::path> scans;
  for (const auto& e : fs::directory_iterator(in)) if (e.path().extension() == ".bin") scans.push_back(e.path());
  std::sort(scans.begin(), scans.end());
  const int last = argc > 5 ? std::min(std::stoi(argv[5]), static_cast<int>(scans.size()) - 1)
                            : static_cast<int>(scans.size()) - 1;
  fs::create_directories(out);
  std::ofstream timing(out / "timing.csv");
  timing << "frame,points,ground_ms\n";

  patchwork::Params params;  // library defaults (KITTI-tuned by the authors)
  patchwork::PatchWorkpp pw(params);
  for (int f = first; f <= last; ++f) {  // every frame, in order; only stride frames are written
    std::ifstream fin(scans[static_cast<size_t>(f)], std::ios::binary | std::ios::ate);
    const size_t n = static_cast<size_t>(fin.tellg()) / (4 * sizeof(float));
    std::vector<float> buf(n * 4);
    fin.seekg(0);
    fin.read(reinterpret_cast<char*>(buf.data()), static_cast<std::streamsize>(buf.size() * sizeof(float)));
    Eigen::MatrixXf cloud = Eigen::Map<Eigen::Matrix<float, Eigen::Dynamic, 4, Eigen::RowMajor>>(buf.data(), n, 4);
    const auto t0 = std::chrono::steady_clock::now();
    pw.estimateGround(cloud);
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    if ((f - first) % stride != 0) continue;
    std::vector<int32_t> label(n, 0);
    const Eigen::VectorXi g = pw.getGroundIndices();
    for (int k = 0; k < g.size(); ++k) label[static_cast<size_t>(g[k])] = -1;
    char name[32];
    std::snprintf(name, sizeof(name), "%06d.bin", f);
    std::ofstream(out / name, std::ios::binary)
        .write(reinterpret_cast<const char*>(label.data()), static_cast<std::streamsize>(n * sizeof(int32_t)));
    timing << f << ',' << n << ',' << ms << '\n';
  }
  std::cerr << "patchwork++ done -> " << out << "\n";
  return 0;
}
