#include "os_core/kitti_io.hpp"

#include <fstream>
#include <stdexcept>

namespace os_core {

Cloud read_kitti_scan(const std::string& path) {
  std::ifstream f(path, std::ios::binary | std::ios::ate);
  if (!f) throw std::runtime_error("cannot open " + path);
  const auto bytes = static_cast<size_t>(f.tellg());
  if (bytes % sizeof(Point) != 0) throw std::runtime_error("not a KITTI scan (size % 16 != 0): " + path);
  Cloud cloud(bytes / sizeof(Point));
  f.seekg(0);
  f.read(reinterpret_cast<char*>(cloud.data()), static_cast<std::streamsize>(bytes));
  return cloud;
}

}  // namespace os_core
