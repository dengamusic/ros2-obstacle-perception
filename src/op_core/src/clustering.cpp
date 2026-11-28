#include "op_core/clustering.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <initializer_list>
#include <numeric>
#include <stdexcept>
#include <unordered_map>

namespace op_core {
namespace {

struct UnionFind {
  std::vector<uint32_t> parent;
  explicit UnionFind(size_t n) : parent(n) { std::iota(parent.begin(), parent.end(), 0u); }
  uint32_t find(uint32_t a) {
    while (parent[a] != a) a = parent[a] = parent[parent[a]];  // path halving
    return a;
  }
  void unite(uint32_t a, uint32_t b) {
    a = find(a);
    b = find(b);
    if (a != b) parent[std::max(a, b)] = std::min(a, b);
  }
};

int64_t cell_key(int x, int y, int z) {
  // 21 bits per axis is +-1e6 cells: enough for any LiDAR range at centimetre cells.
  return (static_cast<int64_t>(x & 0x1FFFFF) << 42) | (static_cast<int64_t>(y & 0x1FFFFF) << 21) |
         static_cast<int64_t>(z & 0x1FFFFF);
}

}  // namespace

EuclideanClustering::EuclideanClustering(ClusterParams params) : params_(params) {
  if (params_.tolerance_min <= 0.f || params_.tolerance_max < params_.tolerance_min || params_.min_points < 1 ||
      params_.max_points < params_.min_points) {
    throw std::invalid_argument(
        "ClusterParams: need 0 < tolerance_min <= tolerance_max, 1 <= min_points <= max_points");
  }
}

std::vector<std::vector<uint32_t>> EuclideanClustering::cluster(const Cloud& cloud,
                                                                const std::vector<uint8_t>& candidate,
                                                                const std::vector<float>& height) const {
  const ClusterParams& p = params_;
  std::vector<uint32_t> pts;  // indices into cloud of the points being clustered
  std::vector<float> range;
  for (uint32_t i = 0; i < cloud.size(); ++i) {
    if (!candidate[i]) continue;
    if (!height.empty() && height[i] > p.max_height) continue;
    const float r = std::hypot(cloud[i].x, cloud[i].y);
    if (r > p.max_range) continue;
    pts.push_back(i);
    range.push_back(r);
  }

  // Cells of edge tolerance_min / sqrt(3): any two points in one cell are closer than the smallest
  // tolerance, so a cell is always one connected piece and the union-find runs over cells, not points.
  // Two cells are then joined as soon as ONE pair of their points is within tolerance, and pairs of cells
  // already in the same component are skipped. This is the same graph as the point-level definition
  // (tests compare it with a brute-force reference) but avoids comparing every pair inside dense walls.
  const float cell = 0.999f * p.tolerance_min / std::sqrt(3.f);
  const int reach = static_cast<int>(std::ceil(p.tolerance_max / cell));
  auto coord = [cell](float v) { return static_cast<int>(std::floor(v / cell)); };

  std::unordered_map<int64_t, uint32_t> cell_id;  // cell key -> dense cell index
  cell_id.reserve(pts.size());
  std::vector<std::vector<uint32_t>> members;  // dense cell index -> positions in pts
  std::vector<std::array<int, 3>> cell_xyz;
  struct Bounds {  // tight box of the cell's points and their horizontal range interval
    float lo[3], hi[3], rmin, rmax;
  };
  std::vector<Bounds> bounds;
  for (uint32_t k = 0; k < pts.size(); ++k) {
    const Point& q = cloud[pts[k]];
    const std::array<int, 3> c{coord(q.x), coord(q.y), coord(q.z)};
    auto [it, inserted] = cell_id.try_emplace(cell_key(c[0], c[1], c[2]), static_cast<uint32_t>(members.size()));
    if (inserted) {
      members.emplace_back();
      cell_xyz.push_back(c);
      bounds.push_back({{q.x, q.y, q.z}, {q.x, q.y, q.z}, range[k], range[k]});
    }
    members[it->second].push_back(k);
    Bounds& b = bounds[it->second];
    const float v[3] = {q.x, q.y, q.z};
    for (int d = 0; d < 3; ++d) {
      b.lo[d] = std::min(b.lo[d], v[d]);
      b.hi[d] = std::max(b.hi[d], v[d]);
    }
    b.rmin = std::min(b.rmin, range[k]);
    b.rmax = std::max(b.rmax, range[k]);
  }
  auto tol_at = [&p](float mean_range) {
    return std::clamp(p.tolerance_min + p.tolerance_per_m * mean_range, p.tolerance_min, p.tolerance_max);
  };

  // Half of the neighbourhood (each unordered cell pair once), pruned to offsets whose closest possible
  // point distance is below tolerance_max.
  std::vector<std::array<int, 3>> offsets;
  for (int dx = 0; dx <= reach; ++dx) {
    for (int dy = -reach; dy <= reach; ++dy) {
      for (int dz = -reach; dz <= reach; ++dz) {
        if (dx == 0 && (dy < 0 || (dy == 0 && dz <= 0))) continue;
        auto gap = [](int d) { return static_cast<float>(std::max(0, std::abs(d) - 1)); };
        const float g = cell * std::sqrt(gap(dx) * gap(dx) + gap(dy) * gap(dy) + gap(dz) * gap(dz));
        if (g < p.tolerance_max) offsets.push_back({dx, dy, dz});
      }
    }
  }

  UnionFind uf(members.size());
  for (uint32_t a = 0; a < members.size(); ++a) {
    const auto& ca = cell_xyz[a];
    for (const auto& o : offsets) {
      auto it = cell_id.find(cell_key(ca[0] + o[0], ca[1] + o[1], ca[2] + o[2]));
      if (it == cell_id.end()) continue;
      const uint32_t b = it->second;
      if (uf.find(a) == uf.find(b)) continue;
      // Box-to-box distance bounds every point pair: closest possible (gap) and farthest possible (span).
      const Bounds &ba = bounds[a], &bb = bounds[b];
      float gap2 = 0.f, span2 = 0.f;
      for (int d = 0; d < 3; ++d) {
        const float g = std::max({0.f, ba.lo[d] - bb.hi[d], bb.lo[d] - ba.hi[d]});
        const float sp = std::max(ba.hi[d], bb.hi[d]) - std::min(ba.lo[d], bb.lo[d]);
        gap2 += g * g;
        span2 += sp * sp;
      }
      const float tol_hi = tol_at(0.5f * (ba.rmax + bb.rmax)), tol_lo = tol_at(0.5f * (ba.rmin + bb.rmin));
      if (gap2 >= tol_hi * tol_hi) continue;  // no pair can be close enough
      bool linked = span2 < tol_lo * tol_lo;  // every pair is close enough
      for (uint32_t k : members[a]) {
        if (linked) break;
        const Point& pa = cloud[pts[k]];
        for (uint32_t m : members[b]) {
          const Point& pb = cloud[pts[m]];
          const float tol = tol_at(0.5f * (range[k] + range[m]));
          const float dx = pa.x - pb.x, dy = pa.y - pb.y, dz = pa.z - pb.z;
          if (dx * dx + dy * dy + dz * dz < tol * tol) {
            linked = true;
            break;
          }
        }
      }
      if (linked) uf.unite(a, b);
    }
  }

  std::unordered_map<uint32_t, std::vector<uint32_t>> groups;
  for (uint32_t c = 0; c < members.size(); ++c) {
    auto& g = groups[uf.find(c)];
    for (uint32_t k : members[c]) g.push_back(pts[k]);
  }
  std::vector<std::vector<uint32_t>> clusters;
  for (auto& [root, idx] : groups) {
    const int n = static_cast<int>(idx.size());
    if (n < p.min_points || n > p.max_points) continue;
    std::sort(idx.begin(), idx.end());
    clusters.push_back(std::move(idx));
  }
  std::sort(clusters.begin(), clusters.end(), [](const auto& a, const auto& b) {
    return a.size() != b.size() ? a.size() > b.size() : a.front() < b.front();  // deterministic order
  });
  return clusters;
}

}  // namespace op_core
