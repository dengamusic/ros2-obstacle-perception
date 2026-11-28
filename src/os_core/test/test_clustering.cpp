#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <random>
#include <set>

#include "os_core/clustering.hpp"

using os_core::ClusterParams;
using os_core::Cloud;
using os_core::EuclideanClustering;

namespace {

// Reference: O(n^2) connected components with the same linking rule.
std::vector<int> brute_force(const Cloud& c, const ClusterParams& p) {
  const size_t n = c.size();
  std::vector<int> comp(n, -1);
  int next = 0;
  for (size_t s = 0; s < n; ++s) {
    if (comp[s] >= 0) continue;
    std::vector<size_t> stack{s};
    comp[s] = next;
    while (!stack.empty()) {
      const size_t a = stack.back();
      stack.pop_back();
      for (size_t b = 0; b < n; ++b) {
        if (comp[b] >= 0) continue;
        const float ra = std::hypot(c[a].x, c[a].y), rb = std::hypot(c[b].x, c[b].y);
        const float tol = std::clamp(p.tolerance_min + p.tolerance_per_m * 0.5f * (ra + rb), p.tolerance_min,
                                     p.tolerance_max);
        const float dx = c[a].x - c[b].x, dy = c[a].y - c[b].y, dz = c[a].z - c[b].z;
        if (dx * dx + dy * dy + dz * dz < tol * tol) {
          comp[b] = next;
          stack.push_back(b);
        }
      }
    }
    ++next;
  }
  return comp;
}

// Canonical partition: set of sorted index sets.
std::set<std::vector<uint32_t>> as_partition(std::vector<std::vector<uint32_t>> clusters) {
  std::set<std::vector<uint32_t>> out;
  for (auto& c : clusters) {
    std::sort(c.begin(), c.end());
    out.insert(c);
  }
  return out;
}

}  // namespace

class ClusteringMatchesBruteForce : public ::testing::TestWithParam<float> {};

TEST_P(ClusteringMatchesBruteForce, RandomClouds) {  // REQ-FUNC-02: exact connected components
  std::mt19937 rng(42);
  std::uniform_real_distribution<float> u(-20.f, 20.f), uz(-1.f, 1.f);
  Cloud c;
  for (int i = 0; i < 1500; ++i) c.push_back({u(rng), u(rng), uz(rng), 0.f});
  ClusterParams p;
  p.tolerance_min = 0.8f;
  p.tolerance_per_m = GetParam();
  p.tolerance_max = 1.6f;
  p.min_points = 1;
  p.max_range = 100.f;
  const auto got = EuclideanClustering(p).cluster(c, std::vector<uint8_t>(c.size(), 1), {});
  const auto ref = brute_force(c, p);
  std::vector<std::vector<uint32_t>> ref_clusters(static_cast<size_t>(*std::max_element(ref.begin(), ref.end()) + 1));
  for (uint32_t i = 0; i < ref.size(); ++i) ref_clusters[static_cast<size_t>(ref[i])].push_back(i);
  EXPECT_EQ(as_partition(got), as_partition(ref_clusters));
}

INSTANTIATE_TEST_SUITE_P(FixedAndRangeAdaptive, ClusteringMatchesBruteForce, ::testing::Values(0.f, 0.03f));

TEST(Clustering, DenseCloudMatchesBruteForce) {
  // Dense blobs fill whole cells, so the box-bound shortcuts (skip / link without point checks) are taken.
  std::mt19937 rng(7);
  std::normal_distribution<float> n(0.f, 0.35f);
  Cloud c;
  for (float cx : {8.f, 9.6f, 15.f})
    for (int i = 0; i < 700; ++i) c.push_back({cx + n(rng), 2.f + n(rng), n(rng), 0.f});
  ClusterParams p;
  p.tolerance_min = 0.3f;
  p.tolerance_per_m = 0.02f;
  p.tolerance_max = 0.9f;
  p.min_points = 1;
  const auto got = EuclideanClustering(p).cluster(c, std::vector<uint8_t>(c.size(), 1), {});
  const auto ref = brute_force(c, p);
  std::vector<std::vector<uint32_t>> ref_clusters(static_cast<size_t>(*std::max_element(ref.begin(), ref.end()) + 1));
  for (uint32_t i = 0; i < ref.size(); ++i) ref_clusters[static_cast<size_t>(ref[i])].push_back(i);
  EXPECT_EQ(as_partition(got), as_partition(ref_clusters));
}

TEST(Clustering, SizeHeightAndRangeFilters) {
  ClusterParams p;
  p.min_points = 3;
  p.max_points = 5;
  p.max_height = 2.f;
  p.max_range = 30.f;
  Cloud c;
  for (int i = 0; i < 4; ++i) c.push_back({10.f + 0.1f * static_cast<float>(i), 0.f, 0.f, 0.f});  // kept
  for (int i = 0; i < 2; ++i) c.push_back({0.f, 10.f + 0.1f * static_cast<float>(i), 0.f, 0.f});  // too small
  for (int i = 0; i < 8; ++i) c.push_back({-10.f + 0.1f * static_cast<float>(i), 0.f, 0.f, 0.f});  // too large
  for (int i = 0; i < 4; ++i) c.push_back({40.f + 0.1f * static_cast<float>(i), 0.f, 0.f, 0.f});  // too far
  std::vector<float> h(c.size(), 0.5f);
  const auto got = EuclideanClustering(p).cluster(c, std::vector<uint8_t>(c.size(), 1), h);
  ASSERT_EQ(got.size(), 1u);
  EXPECT_EQ(got[0].size(), 4u);
  std::fill(h.begin(), h.end(), 3.f);  // everything above max_height
  EXPECT_TRUE(EuclideanClustering(p).cluster(c, std::vector<uint8_t>(c.size(), 1), h).empty());
}

TEST(Clustering, RespectsCandidateMask) {
  Cloud c{{5.f, 0.f, 0.f, 0.f}, {5.1f, 0.f, 0.f, 0.f}, {5.2f, 0.f, 0.f, 0.f}};
  ClusterParams p;
  p.min_points = 1;
  const auto got = EuclideanClustering(p).cluster(c, {1, 0, 1}, {});
  // Point 1 is masked out, so 0 and 2 (0.2 m apart) still link directly.
  ASSERT_EQ(got.size(), 1u);
  EXPECT_EQ(got[0].size(), 2u);
}

TEST(Clustering, RejectsBadParams) {
  ClusterParams p;
  p.tolerance_max = 0.1f;  // below tolerance_min
  EXPECT_THROW(EuclideanClustering{p}, std::invalid_argument);
}
