#include "os_core/painting.hpp"

#include <cmath>

namespace os_core {

std::vector<uint8_t> paint(const Cloud& cloud, const Projection& P, const ClassMask& mask, float min_depth) {
  std::vector<uint8_t> out(cloud.size(), kUnpainted);
  if (mask.data == nullptr || mask.width <= 0 || mask.height <= 0) return out;
  for (size_t i = 0; i < cloud.size(); ++i) {
    const double x = cloud[i].x, y = cloud[i].y, z = cloud[i].z;
    const double w = P[8] * x + P[9] * y + P[10] * z + P[11];
    if (!(w > min_depth)) continue;  // also rejects NaN
    const double u = (P[0] * x + P[1] * y + P[2] * z + P[3]) / w;
    const double v = (P[4] * x + P[5] * y + P[6] * z + P[7]) / w;
    const long col = std::lround(u), row = std::lround(v);
    if (col < 0 || row < 0 || col >= mask.width || row >= mask.height) continue;
    out[i] = mask.data[static_cast<size_t>(row) * static_cast<size_t>(mask.width) + static_cast<size_t>(col)];
  }
  return out;
}

Vote vote(const std::vector<uint8_t>& painted, const std::vector<uint32_t>& cluster,
          const std::array<uint8_t, 256>& group, uint32_t min_painted) {
  std::array<uint32_t, 256> count{};
  uint32_t total = 0;
  for (uint32_t i : cluster) {
    const uint8_t c = painted[i];
    if (c == kUnpainted || group[c] == kUnpainted) continue;
    ++count[group[c]];
    ++total;
  }
  Vote v;
  v.painted = total;
  if (total < min_painted) return v;
  uint32_t best = 0;
  for (int g = 0; g < 255; ++g) {
    if (count[static_cast<size_t>(g)] > best) {
      best = count[static_cast<size_t>(g)];
      v.cls = static_cast<uint8_t>(g);
    }
  }
  v.fraction = static_cast<float>(best) / static_cast<float>(total);
  return v;
}

std::array<uint8_t, 256> cityscapes_object_groups() {
  std::array<uint8_t, 256> g;
  g.fill(kUnpainted);
  for (int c : {0, 1, 2, 3, 4, 5, 6, 7, 8, 9}) g[static_cast<size_t>(c)] = kBackground;  // road ... terrain
  g[11] = kPedestrian;                                                                   // person
  for (int c : {12, 17, 18}) g[static_cast<size_t>(c)] = kTwoWheeler;                    // rider, motorcycle, bicycle
  for (int c : {13, 14, 15, 16}) g[static_cast<size_t>(c)] = kVehicle;                   // car, truck, bus, train
  return g;
}

uint8_t size_rule_group(const Box& b) {
  if (b.length >= 2.5f && b.length <= 12.f && b.width >= 1.2f && b.width <= 3.f && b.height >= 1.f && b.height <= 4.f) {
    return kVehicle;
  }
  if (b.length <= 1.2f && b.width <= 1.2f && b.height >= 1.f && b.height <= 2.2f) return kPedestrian;
  if (b.length > 1.2f && b.length <= 2.5f && b.width <= 1.2f && b.height >= 0.8f && b.height <= 2.2f)
    return kTwoWheeler;
  return kBackground;
}

}  // namespace os_core
