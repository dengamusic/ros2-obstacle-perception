// Oriented bounding box of a cluster by L-shape fitting (Zhang et al. 2017, "Efficient L-Shape Fitting
// for Vehicle Detection Using Laser Scanners", closeness criterion). A LiDAR sees one or two sides of a
// vehicle, so the min-area rectangle is biased; the closeness criterion instead picks the heading whose
// rectangle edges have the most points close to them. Vertical extent is min/max z.
#pragma once

#include <cstdint>
#include <vector>

#include "os_core/types.hpp"

namespace os_core {

struct BoxFitParams {
  float angle_step_deg = 1.f;     // final heading resolution
  float coarse_step_deg = 5.f;    // first pass; then refine +-coarse_step at angle_step. <= angle_step: exhaustive
  float min_distance = 0.01f;     // m, floor in the closeness score (avoids 1/0)
};

Box fit_box(const Cloud& cloud, const std::vector<uint32_t>& indices, const BoxFitParams& params = {});

}  // namespace os_core
