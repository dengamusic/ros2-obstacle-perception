// Rolling processing-time statistics for a node's diagnostics.
#pragma once

#include <algorithm>
#include <deque>
#include <vector>

namespace os_nodes {

class TimingStats {
 public:
  explicit TimingStats(size_t window = 100) : window_(window) {}
  void add(double ms) {
    samples_.push_back(ms);
    if (samples_.size() > window_) samples_.pop_front();
  }
  bool empty() const { return samples_.empty(); }
  // Nearest-rank percentile over the window, q in [0, 1].
  double percentile(double q) const {
    if (samples_.empty()) return 0.0;
    std::vector<double> v(samples_.begin(), samples_.end());
    const size_t k = std::min(v.size() - 1, static_cast<size_t>(q * static_cast<double>(v.size())));
    std::nth_element(v.begin(), v.begin() + static_cast<long>(k), v.end());
    return v[k];
  }

 private:
  size_t window_;
  std::deque<double> samples_;
};

}  // namespace os_nodes
