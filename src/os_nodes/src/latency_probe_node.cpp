// End-to-end latency probe: wall time from a scan arriving at the stack's input topic to the object list for
// that scan arriving at the output topic, as a downstream consumer sees it.
//   in:  ~/input/points   (any type; taken serialised - only the header stamp is read, no 2 MB deserialisation)
//        ~/input/objects  autoware_perception_msgs/DetectedObjects
//   out: ~/latency        std_msgs/Float64MultiArray [stamp_s, latency_ms], one per object list
// Runs in C++ with steady_clock so the measurement itself adds well under a millisecond.
#include <autoware_perception_msgs/msg/detected_objects.hpp>
#include <rclcpp/rclcpp.hpp>
#include <rclcpp/serialized_message.hpp>
#include <rclcpp_components/register_node_macro.hpp>
#include <std_msgs/msg/float64_multi_array.hpp>

#include <chrono>
#include <cstring>
#include <map>
#include <mutex>

namespace os_nodes {

class LatencyProbeNode : public rclcpp::Node {
 public:
  explicit LatencyProbeNode(const rclcpp::NodeOptions& options) : rclcpp::Node("latency_probe", options) {
    const std::string points_type = declare_parameter("points_type", std::string("sensor_msgs/msg/PointCloud2"));
    pub_ = create_publisher<std_msgs::msg::Float64MultiArray>("~/latency", rclcpp::QoS(100).reliable());
    points_sub_ = create_generic_subscription("~/input/points", points_type, rclcpp::SensorDataQoS(),
                                              [this](std::shared_ptr<rclcpp::SerializedMessage> m) {
                                                const auto t = std::chrono::steady_clock::now();
                                                // CDR: 4-byte encapsulation header, then header.stamp {int32 sec,
                                                // uint32 nanosec}, little endian.
                                                const auto& raw = m->get_rcl_serialized_message();
                                                if (raw.buffer_length < 12) return;
                                                int32_t sec;
                                                uint32_t nsec;
                                                std::memcpy(&sec, raw.buffer + 4, 4);
                                                std::memcpy(&nsec, raw.buffer + 8, 4);
                                                std::lock_guard<std::mutex> lock(mutex_);
                                                arrivals_[static_cast<int64_t>(sec) * 1000000000LL + nsec] = t;
                                                while (arrivals_.size() > 200) arrivals_.erase(arrivals_.begin());
                                              });
    objects_sub_ = create_subscription<autoware_perception_msgs::msg::DetectedObjects>(
        "~/input/objects", rclcpp::QoS(10), [this](autoware_perception_msgs::msg::DetectedObjects::ConstSharedPtr m) {
          const auto t = std::chrono::steady_clock::now();
          const int64_t key = static_cast<int64_t>(m->header.stamp.sec) * 1000000000LL + m->header.stamp.nanosec;
          std::chrono::steady_clock::time_point t_in;
          {
            std::lock_guard<std::mutex> lock(mutex_);
            auto it = arrivals_.find(key);
            if (it == arrivals_.end()) return;
            t_in = it->second;
          }
          std_msgs::msg::Float64MultiArray out;
          out.data = {static_cast<double>(key) * 1e-9, std::chrono::duration<double, std::milli>(t - t_in).count()};
          pub_->publish(out);
        });
  }

 private:
  std::mutex mutex_;
  std::map<int64_t, std::chrono::steady_clock::time_point> arrivals_;
  rclcpp::GenericSubscription::SharedPtr points_sub_;
  rclcpp::Subscription<autoware_perception_msgs::msg::DetectedObjects>::SharedPtr objects_sub_;
  rclcpp::Publisher<std_msgs::msg::Float64MultiArray>::SharedPtr pub_;
};

}  // namespace os_nodes

RCLCPP_COMPONENTS_REGISTER_NODE(os_nodes::LatencyProbeNode)
