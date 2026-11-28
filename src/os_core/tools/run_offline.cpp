// Offline runner: the same core algorithms the ROS nodes call, run directly on a KITTI velodyne folder.
// Used for parameter tuning on the training sequences and for the held-out evaluation; the SIL test checks
// that the ROS stack produces the same per-point output on a recorded bag.
//
// Output per frame: <out>/<frame>.bin, int32 per input point:
//   -2 ignored (outside the grid / ego vehicle), -1 ground, 0 obstacle point in no cluster, k >= 1 cluster id.
// Plus <out>/timing.csv (ms per stage per frame) and <out>/boxes.csv.
#include <pcl/point_types.h>
#include <pcl/search/kdtree.h>
#include <pcl/segmentation/extract_clusters.h>

#include <atomic>
#include <chrono>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include "os_core/box_fit.hpp"
#include "os_core/clustering.hpp"
#include "os_core/ground_segmentation.hpp"
#include "os_core/kitti_io.hpp"
#include "os_core/params_yaml.hpp"

namespace fs = std::filesystem;
using Clock = std::chrono::steady_clock;

namespace {

struct Args {
  std::string velodyne_dir, out_dir, params;
  std::string ground = "ours";   // ours | height | from  (from = read labels written by another method)
  std::string ground_from;       // dir with <frame>.bin int32 labels (-1 ground) when ground == from
  std::string cluster = "ours";  // ours | pcl  (pcl = PCL EuclideanClusterExtraction, tolerance_min)
  float height_threshold = 0.25f;  // height baseline: ground if z < -sensor_height + threshold
  int first = 0, last = -1, threads = 1, stride = 1;
};

void usage() {
  std::cerr << "run_offline --velodyne DIR --out DIR --params YAML [--ground ours|height | --ground_from DIR]\n"
               "            [--cluster ours|pcl]\n"
               "            [--height_threshold M] [--first N] [--last N] [--stride N] [--threads N]\n";
}

double ms_since(Clock::time_point t0) {
  return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
}

std::vector<std::vector<uint32_t>> pcl_clusters(const os_core::Cloud& cloud, const std::vector<uint8_t>& cand,
                                                const std::vector<float>& height, const os_core::ClusterParams& p) {
  pcl::PointCloud<pcl::PointXYZ>::Ptr pc(new pcl::PointCloud<pcl::PointXYZ>);
  std::vector<uint32_t> map;
  for (uint32_t i = 0; i < cloud.size(); ++i) {
    if (!cand[i] || height[i] > p.max_height || std::hypot(cloud[i].x, cloud[i].y) > p.max_range) continue;
    pc->push_back(pcl::PointXYZ(cloud[i].x, cloud[i].y, cloud[i].z));
    map.push_back(i);
  }
  std::vector<std::vector<uint32_t>> out;
  if (pc->empty()) return out;
  pcl::search::KdTree<pcl::PointXYZ>::Ptr tree(new pcl::search::KdTree<pcl::PointXYZ>);
  tree->setInputCloud(pc);
  pcl::EuclideanClusterExtraction<pcl::PointXYZ> ec;
  ec.setClusterTolerance(p.tolerance_min);
  ec.setMinClusterSize(p.min_points);
  ec.setMaxClusterSize(p.max_points);
  ec.setSearchMethod(tree);
  ec.setInputCloud(pc);
  std::vector<pcl::PointIndices> found;
  ec.extract(found);
  for (const auto& c : found) {
    std::vector<uint32_t> v;
    for (int k : c.indices) v.push_back(map[static_cast<size_t>(k)]);
    out.push_back(std::move(v));
  }
  return out;
}

}  // namespace

int main(int argc, char** argv) {
  Args a;
  for (int i = 1; i < argc; ++i) {
    const std::string k = argv[i];
    auto next = [&]() -> std::string {
      if (i + 1 >= argc) throw std::runtime_error("missing value for " + k);
      return argv[++i];
    };
    if (k == "--velodyne") a.velodyne_dir = next();
    else if (k == "--out") a.out_dir = next();
    else if (k == "--params") a.params = next();
    else if (k == "--ground") a.ground = next();
    else if (k == "--cluster") a.cluster = next();
    else if (k == "--ground_from") { a.ground_from = next(); a.ground = "from"; }
    else if (k == "--height_threshold") a.height_threshold = std::stof(next());
    else if (k == "--first") a.first = std::stoi(next());
    else if (k == "--last") a.last = std::stoi(next());
    else if (k == "--stride") a.stride = std::stoi(next());
    else if (k == "--threads") a.threads = std::stoi(next());
    else { usage(); return 2; }
  }
  if (a.velodyne_dir.empty() || a.out_dir.empty() || a.params.empty()) { usage(); return 2; }

  std::vector<fs::path> scans;
  for (const auto& e : fs::directory_iterator(a.velodyne_dir)) {
    if (e.path().extension() == ".bin") scans.push_back(e.path());
  }
  std::sort(scans.begin(), scans.end());
  const int last = a.last < 0 ? static_cast<int>(scans.size()) - 1 : std::min(a.last, static_cast<int>(scans.size()) - 1);
  std::vector<int> frames;
  for (int f = a.first; f <= last; f += a.stride) frames.push_back(f);

  const os_core::GroundSegmentation ground(os_core::load_ground_params(a.params));
  const os_core::EuclideanClustering clustering(os_core::load_cluster_params(a.params));
  fs::create_directories(a.out_dir);

  std::mutex io_mutex;
  std::ofstream timing(fs::path(a.out_dir) / "timing.csv"), boxes(fs::path(a.out_dir) / "boxes.csv");
  timing << "frame,points,ground_ms,cluster_ms,box_ms,clusters\n";
  boxes << "frame,cluster,points,cx,cy,cz,length,width,height,yaw\n";

  std::atomic<size_t> next_job{0};
  auto worker = [&]() {
    for (size_t j = next_job++; j < frames.size(); j = next_job++) {
      const int f = frames[j];
      const os_core::Cloud cloud = os_core::read_kitti_scan(scans[static_cast<size_t>(f)].string());

      auto t0 = Clock::now();
      os_core::GroundResult g;
      if (a.ground == "from") {
        // External ground labels carry no plane, so height above ground is approximated from the nominal
        // sensor height; this only feeds the clustering height filter.
        std::vector<int32_t> ext(cloud.size());
        char name[32];
        std::snprintf(name, sizeof(name), "%06d.bin", f);
        std::ifstream fin(fs::path(a.ground_from) / name, std::ios::binary);
        if (!fin.read(reinterpret_cast<char*>(ext.data()), static_cast<std::streamsize>(ext.size() * sizeof(int32_t)))) {
          throw std::runtime_error(std::string("cannot read ground labels for frame ") + name);
        }
        g.label.resize(cloud.size());
        g.height.resize(cloud.size());
        for (size_t i = 0; i < cloud.size(); ++i) {
          const float r = std::hypot(cloud[i].x, cloud[i].y);
          g.height[i] = cloud[i].z + ground.params().sensor_height;
          g.label[i] = r < ground.params().min_range ? os_core::kIgnored
                       : (ext[i] == -1 ? os_core::kGround : os_core::kObstacle);
        }
      } else if (a.ground == "height") {
        g.label.resize(cloud.size());
        g.height.resize(cloud.size());
        const float floor_z = -ground.params().sensor_height;
        for (size_t i = 0; i < cloud.size(); ++i) {
          const float r = std::hypot(cloud[i].x, cloud[i].y);
          g.height[i] = cloud[i].z - floor_z;
          g.label[i] = r < ground.params().min_range ? os_core::kIgnored
                       : (g.height[i] < a.height_threshold ? os_core::kGround : os_core::kObstacle);
        }
      } else {
        g = ground.segment(cloud);
      }
      const double ground_ms = ms_since(t0);

      std::vector<uint8_t> cand(cloud.size());
      for (size_t i = 0; i < cloud.size(); ++i) cand[i] = g.label[i] == os_core::kObstacle;
      t0 = Clock::now();
      const auto clusters = a.cluster == "pcl" ? pcl_clusters(cloud, cand, g.height, clustering.params())
                                               : clustering.cluster(cloud, cand, g.height);
      const double cluster_ms = ms_since(t0);

      t0 = Clock::now();
      std::vector<os_core::Box> fitted;
      for (const auto& c : clusters) fitted.push_back(os_core::fit_box(cloud, c));
      const double box_ms = ms_since(t0);

      std::vector<int32_t> out(cloud.size());
      for (size_t i = 0; i < cloud.size(); ++i) {
        out[i] = g.label[i] == os_core::kIgnored ? -2 : (g.label[i] == os_core::kGround ? -1 : 0);
      }
      for (size_t c = 0; c < clusters.size(); ++c) {
        for (uint32_t i : clusters[c]) out[i] = static_cast<int32_t>(c + 1);
      }
      char name[32];
      std::snprintf(name, sizeof(name), "%06d.bin", f);
      std::ofstream(fs::path(a.out_dir) / name, std::ios::binary)
          .write(reinterpret_cast<const char*>(out.data()), static_cast<std::streamsize>(out.size() * sizeof(int32_t)));

      std::lock_guard<std::mutex> lock(io_mutex);
      timing << f << ',' << cloud.size() << ',' << ground_ms << ',' << cluster_ms << ',' << box_ms << ','
             << clusters.size() << '\n';
      for (size_t c = 0; c < clusters.size(); ++c) {
        const auto& b = fitted[c];
        boxes << f << ',' << c + 1 << ',' << clusters[c].size() << ',' << b.cx << ',' << b.cy << ',' << b.cz << ','
              << b.length << ',' << b.width << ',' << b.height << ',' << b.yaw << '\n';
      }
    }
  };
  std::vector<std::thread> pool;
  for (int t = 0; t < std::max(1, a.threads); ++t) pool.emplace_back(worker);
  for (auto& t : pool) t.join();
  std::cerr << "processed " << frames.size() << " frames -> " << a.out_dir << "\n";
  return 0;
}
