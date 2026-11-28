// Ground segmentation by local plane fits on a polar grid.
//
// The cloud is split into concentric zones (rings x sectors), so bins near the sensor are small and
// bins far away are large, roughly following the point density of a spinning LiDAR. In each bin a
// plane is fitted to the lowest points (seed selection + iterated PCA, after Zermas et al. 2017,
// "Fast segmentation of 3D point clouds"; zone layout after Lim et al. 2021, "Patchwork"). A plane is
// accepted only if it is flat enough and continues the ground height of the bin just inside it, so a
// bin filled by a car's flank or roof does not become "ground". Rejected or sparse bins inherit the
// inner neighbour's plane, as do bins whose points are nearly a line (a single ring arc far away), which
// fit a tilted plane. Points below a plane, or within `plane_distance` above it, are ground.
#pragma once

#include <cstdint>
#include <vector>

#include "os_core/types.hpp"

namespace os_core {

struct GroundParams {
  float sensor_height = 1.73f;  // m; ground height assumed for the innermost bins
  // Zone boundaries in metres (size = zones + 1) and the grid inside each zone.
  std::vector<float> zone_edges{2.7f, 12.0f, 30.0f, 50.0f, 80.0f};
  std::vector<int> zone_rings{2, 4, 4, 4};
  std::vector<int> zone_sectors{16, 32, 54, 32};
  int num_lowest = 20;           // points averaged for the lowest-point representative
  float seed_threshold = 0.4f;   // m above that representative to count as a seed
  float plane_distance = 0.15f;  // m above the plane still counted as ground
  int iterations = 3;
  float max_slope_deg = 15.f;    // max tilt of an accepted plane
  float max_height_step = 0.4f;  // m; max jump of plane height against the inner bin
  int min_points = 10;           // fewer points: inherit the inner plane
  float min_planarity = 0.01f;   // middle / largest eigenvalue of the fit points; below: a line, not a plane
  float min_range = 2.7f;        // closer points (ego vehicle) are ignored: neither ground nor obstacle
};

struct GroundResult {
  // Per input point: 1 ground, 0 obstacle candidate, 2 ignored (outside the grid).
  std::vector<uint8_t> label;
  // Per input point: signed height above the local ground plane (m).
  std::vector<float> height;
};

enum : uint8_t { kObstacle = 0, kGround = 1, kIgnored = 2 };

class GroundSegmentation {
 public:
  explicit GroundSegmentation(GroundParams params);
  GroundResult segment(const Cloud& cloud) const;
  const GroundParams& params() const { return params_; }

 private:
  GroundParams params_;
};

}  // namespace os_core
