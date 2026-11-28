#include <gtest/gtest.h>

#include "os_core/params_yaml.hpp"

TEST(ParamsYaml, OverridesOnlyGivenKeys) {
  const std::string path = std::string(TEST_DATA_DIR) + "/params.yaml";
  const auto g = os_core::load_ground_params(path);
  EXPECT_FLOAT_EQ(g.sensor_height, 1.5f);
  EXPECT_EQ(g.zone_rings, (std::vector<int>{1, 2, 2, 2}));
  EXPECT_FLOAT_EQ(g.plane_distance, os_core::GroundParams{}.plane_distance);
  const auto c = os_core::load_cluster_params(path);
  EXPECT_FLOAT_EQ(c.tolerance_min, 0.3f);
  EXPECT_EQ(c.max_points, 999);
  EXPECT_EQ(c.min_points, os_core::ClusterParams{}.min_points);
}

TEST(ParamsYaml, MissingSectionThrows) {
  EXPECT_THROW(os_core::load_ground_params(std::string(TEST_DATA_DIR) + "/params.yaml", "nope"), std::runtime_error);
}
