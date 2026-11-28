// Camera-LiDAR fusion by point painting (Vora et al. 2020, "PointPainting"): project each LiDAR point
// into the camera's semantic mask and read the class under it; a cluster's class is the majority of its
// painted points. Points behind the camera or outside the image stay unpainted, so objects outside the
// camera's ~90 degree field of view keep the LiDAR-only "unknown" class.
#pragma once

#include <array>
#include <cstdint>
#include <vector>

#include "op_core/types.hpp"

namespace op_core {

constexpr uint8_t kUnpainted = 255;

// Row-major 3x4 projection from the cloud frame to pixels: [u v w]^T = P [x y z 1]^T, pixel = (u/w, v/w).
using Projection = std::array<double, 12>;

struct ClassMask {
  int width = 0, height = 0;
  const uint8_t* data = nullptr;  // row-major, one class id per pixel
};

// Class under each point (kUnpainted if not visible). min_depth rejects points at or behind the camera.
std::vector<uint8_t> paint(const Cloud& cloud, const Projection& P, const ClassMask& mask, float min_depth = 0.5f);

struct Vote {
  uint8_t cls = kUnpainted;  // winning class among the given groups; kUnpainted if too few painted points
  float fraction = 0.f;      // share of the cluster's painted points that voted for it
  uint32_t painted = 0;      // painted points in the cluster
};

// Majority vote over one cluster. `group[c]` maps a mask class to a voting group (e.g. rider and bicycle
// both to "cyclist"); classes mapped to kUnpainted do not vote. Needs at least `min_painted` voting points.
Vote vote(const std::vector<uint8_t>& painted, const std::vector<uint32_t>& cluster,
          const std::array<uint8_t, 256>& group, uint32_t min_painted = 5);

// Object groups used for cluster classes. A "background" group exists so that a wall with a few car-coloured
// pixels bled onto it is not called a car: background votes compete with object votes.
enum ObjectGroup : uint8_t { kBackground = 0, kVehicle = 1, kPedestrian = 2, kTwoWheeler = 3 };

// Cityscapes train id (0..18) -> ObjectGroup. Sky (10) does not vote (LiDAR points cannot be sky; a point
// painted sky is a calibration or timing error, not evidence).
std::array<uint8_t, 256> cityscapes_object_groups();

// LiDAR-only class from box dimensions (typical sizes of cars/vans/trucks, standing people, bikes), used when
// the camera is unavailable. Must match op_tools/eval_fusion.py:size_rule, which scores it.
uint8_t size_rule_group(const Box& box);

}  // namespace op_core
