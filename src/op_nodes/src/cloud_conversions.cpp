#include "op_nodes/cloud_conversions.hpp"

#include <cstring>
#include <sensor_msgs/point_cloud2_iterator.hpp>
#include <stdexcept>

namespace op_nodes {

op_core::Cloud from_msg(const sensor_msgs::msg::PointCloud2& msg) {
  bool has_x = false, has_i = false;
  for (const auto& f : msg.fields) {
    has_x |= f.name == "x";
    has_i |= f.name == "intensity";
  }
  if (!has_x) throw std::runtime_error("PointCloud2 has no x/y/z fields");
  op_core::Cloud cloud;
  cloud.reserve(static_cast<size_t>(msg.width) * msg.height);
  sensor_msgs::PointCloud2ConstIterator<float> x(msg, "x"), y(msg, "y"), z(msg, "z");
  if (has_i) {
    sensor_msgs::PointCloud2ConstIterator<float> it(msg, "intensity");
    for (; x != x.end(); ++x, ++y, ++z, ++it) cloud.push_back({*x, *y, *z, *it});
  } else {
    for (; x != x.end(); ++x, ++y, ++z) cloud.push_back({*x, *y, *z, 0.f});
  }
  return cloud;
}

sensor_msgs::msg::PointCloud2 to_msg(const op_core::Cloud& cloud, const std::vector<uint32_t>& selected,
                                     const Channels& channels, const std_msgs::msg::Header& header) {
  sensor_msgs::msg::PointCloud2 msg;
  msg.header = header;
  msg.height = 1;
  msg.is_dense = false;
  msg.is_bigendian = false;
  uint32_t offset = 0;
  auto add = [&](const std::string& name, uint8_t type) {
    sensor_msgs::msg::PointField f;
    f.name = name;
    f.offset = offset;
    f.datatype = type;
    f.count = 1;
    msg.fields.push_back(f);
    offset += 4;
  };
  for (const char* n : {"x", "y", "z", "intensity"}) add(n, sensor_msgs::msg::PointField::FLOAT32);
  for (const auto& c : channels.f32) add(c.first, sensor_msgs::msg::PointField::FLOAT32);
  for (const auto& c : channels.u32) add(c.first, sensor_msgs::msg::PointField::UINT32);
  msg.point_step = offset;
  msg.width = static_cast<uint32_t>(selected.size());
  msg.row_step = msg.point_step * msg.width;
  msg.data.resize(static_cast<size_t>(msg.row_step));
  uint8_t* out = msg.data.data();
  for (size_t k = 0; k < selected.size(); ++k) {
    const op_core::Point& p = cloud[selected[k]];
    float xyzi[4] = {p.x, p.y, p.z, p.intensity};
    std::memcpy(out, xyzi, sizeof(xyzi));
    out += sizeof(xyzi);
    for (const auto& c : channels.f32) {
      std::memcpy(out, &(*c.second)[k], 4);
      out += 4;
    }
    for (const auto& c : channels.u32) {
      std::memcpy(out, &(*c.second)[k], 4);
      out += 4;
    }
  }
  return msg;
}

}  // namespace op_nodes
