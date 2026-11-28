// Euclidean clustering of obstacle points with a range-dependent tolerance.
//
// Two points are linked when they are closer than tol(r) = clamp(tolerance_min + tolerance_per_m * r,
// tolerance_min, tolerance_max), with r the mean horizontal range of the pair; clusters are the
// connected components of that graph (union-find over a hash grid of cell size tolerance_max). With
// tolerance_per_m = 0 this is exactly PCL's EuclideanClusterExtraction, which Autoware's
// euclidean_cluster wraps; the range term exists because a spinning LiDAR's rings spread apart with
// distance, so a fixed tolerance splits far objects.
#pragma once

#include <cstdint>
#include <vector>

#include "op_core/types.hpp"

namespace op_core {

struct ClusterParams {
  float tolerance_min = 0.5f;    // m
  float tolerance_per_m = 0.0f;  // m of tolerance added per m of range
  float tolerance_max = 0.5f;    // m; also the grid cell size
  int min_points = 10;
  int max_points = 20000;
  float max_height = 3.5f;  // m above local ground; higher points (trees, signs) are not clustered
  float max_range = 50.f;   // m, horizontal
};

class EuclideanClustering {
 public:
  explicit EuclideanClustering(ClusterParams params);

  // `candidate` selects the points to cluster (e.g. ground segmentation said "obstacle");
  // `height` is the height above ground per point (may be empty: no height filter).
  // Returns clusters as point-index lists, largest first.
  std::vector<std::vector<uint32_t>> cluster(const Cloud& cloud, const std::vector<uint8_t>& candidate,
                                             const std::vector<float>& height) const;
  const ClusterParams& params() const { return params_; }

 private:
  ClusterParams params_;
};

}  // namespace op_core
