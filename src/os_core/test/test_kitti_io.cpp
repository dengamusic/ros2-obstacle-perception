#include <gtest/gtest.h>

#include <cstdio>
#include <fstream>
#include <stdexcept>

#include "os_core/kitti_io.hpp"
#include "os_core/painting.hpp"

TEST(KittiIo, ReadsFloat32Quadruples) {
  const std::string path = ::testing::TempDir() + "scan.bin";
  const float data[8] = {1, 2, 3, 0.5f, 4, 5, 6, 0.25f};
  std::ofstream(path, std::ios::binary).write(reinterpret_cast<const char*>(data), sizeof(data));
  const auto c = os_core::read_kitti_scan(path);
  ASSERT_EQ(c.size(), 2u);
  EXPECT_FLOAT_EQ(c[1].z, 6.f);
  EXPECT_FLOAT_EQ(c[1].intensity, 0.25f);
  std::remove(path.c_str());
}

TEST(KittiIo, RejectsMissingAndTruncatedFiles) {
  EXPECT_THROW(os_core::read_kitti_scan("/nonexistent/scan.bin"), std::runtime_error);
  const std::string path = ::testing::TempDir() + "bad.bin";
  std::ofstream(path, std::ios::binary).write("abcdef", 6);  // not a multiple of 16 bytes
  EXPECT_THROW(os_core::read_kitti_scan(path), std::runtime_error);
  std::remove(path.c_str());
}

TEST(Painting, CityscapesGroups) {
  const auto g = os_core::cityscapes_object_groups();
  EXPECT_EQ(g[0], os_core::kBackground);   // road
  EXPECT_EQ(g[10], os_core::kUnpainted);   // sky does not vote
  EXPECT_EQ(g[11], os_core::kPedestrian);  // person
  EXPECT_EQ(g[12], os_core::kTwoWheeler);  // rider
  EXPECT_EQ(g[13], os_core::kVehicle);     // car
  EXPECT_EQ(g[18], os_core::kTwoWheeler);  // bicycle
  EXPECT_EQ(g[19], os_core::kUnpainted);   // not a Cityscapes class
}
