#include <gtest/gtest.h>

#include <cstdio>
#include <fstream>
#include <stdexcept>

#include "op_core/kitti_io.hpp"
#include "op_core/painting.hpp"

TEST(KittiIo, ReadsFloat32Quadruples) {
  const std::string path = ::testing::TempDir() + "scan.bin";
  const float data[8] = {1, 2, 3, 0.5f, 4, 5, 6, 0.25f};
  std::ofstream(path, std::ios::binary).write(reinterpret_cast<const char*>(data), sizeof(data));
  const auto c = op_core::read_kitti_scan(path);
  ASSERT_EQ(c.size(), 2u);
  EXPECT_FLOAT_EQ(c[1].z, 6.f);
  EXPECT_FLOAT_EQ(c[1].intensity, 0.25f);
  std::remove(path.c_str());
}

TEST(KittiIo, RejectsMissingAndTruncatedFiles) {
  EXPECT_THROW(op_core::read_kitti_scan("/nonexistent/scan.bin"), std::runtime_error);
  const std::string path = ::testing::TempDir() + "bad.bin";
  std::ofstream(path, std::ios::binary).write("abcdef", 6);  // not a multiple of 16 bytes
  EXPECT_THROW(op_core::read_kitti_scan(path), std::runtime_error);
  std::remove(path.c_str());
}

TEST(Painting, CityscapesGroups) {
  const auto g = op_core::cityscapes_object_groups();
  EXPECT_EQ(g[0], op_core::kBackground);   // road
  EXPECT_EQ(g[10], op_core::kUnpainted);   // sky does not vote
  EXPECT_EQ(g[11], op_core::kPedestrian);  // person
  EXPECT_EQ(g[12], op_core::kTwoWheeler);  // rider
  EXPECT_EQ(g[13], op_core::kVehicle);     // car
  EXPECT_EQ(g[18], op_core::kTwoWheeler);  // bicycle
  EXPECT_EQ(g[19], op_core::kUnpainted);   // not a Cityscapes class
}
