"""Fault injector for software-in-the-loop tests: sits between the recorded sensors and the stack.

Subscribes to the raw topics (bag replayed with /sensing/... remapped to /raw/...), applies the faults of a
scenario file at the scheduled sensor times, and republishes on the normal /sensing/... topics.
On every change of the active fault it publishes its name on /fault_injection/state (reliable, one message
per change; "none" when clean; tagged " t=<stamp>" with the first affected message's stamp), which the SIL
test uses as ground truth for detection times.

Scenario YAML:  faults: [{type: camera_blackout, start: 5.0, end: 8.0}, {type: camera_blur, sigma: 4.0, ...}]
Times are seconds after the first LiDAR scan's header stamp.

  camera_blackout   all-zero image             camera_blur     Gaussian blur, `sigma` px
  camera_frozen     last good image repeated   camera_dropout  no images
  lidar_dropout     no scans                   lidar_sparse    points in a `blocked_deg` sector removed
"""
import cv2
import numpy as np
import rclpy
import yaml
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, qos_profile_sensor_data
from sensor_msgs.msg import Image, PointCloud2
from std_msgs.msg import String


class FaultInjector(Node):
    def __init__(self):
        super().__init__("fault_injector")
        path = self.declare_parameter("scenario", "").value
        self.faults = []
        if path:
            with open(path) as f:
                self.faults = yaml.safe_load(f).get("faults", [])
        self.t0 = None
        self.last_good_image = None
        self.state = None
        self.pub_points = self.create_publisher(PointCloud2, "/sensing/lidar/points", qos_profile_sensor_data)
        self.pub_image = self.create_publisher(Image, "/sensing/camera/image_raw", qos_profile_sensor_data)
        self.pub_state = self.create_publisher(String, "/fault_injection/state",
                                               QoSProfile(depth=50, reliability=ReliabilityPolicy.RELIABLE))
        self.create_subscription(PointCloud2, "/raw/lidar/points", self.on_points, qos_profile_sensor_data)
        self.create_subscription(Image, "/raw/camera/image_raw", self.on_image, qos_profile_sensor_data)

    def active(self, stamp, prefix):
        if self.t0 is None:
            return None
        t = stamp.sec + stamp.nanosec * 1e-9 - self.t0
        for f in self.faults:
            if f["type"].startswith(prefix) and f["start"] <= t < f["end"]:
                return f
        return None

    def report(self, stamp):
        t = stamp.sec + stamp.nanosec * 1e-9 - self.t0
        names = [f["type"] for f in self.faults if f["start"] <= t < f["end"]]
        state = ",".join(names) if names else "none"
        if state != self.state:
            self.state = state
            # Tagged with the stamp of the first message published in the new state (sensor time), so tests
            # measure detection delays independent of this node's own queueing.
            self.pub_state.publish(String(data=f"{state} t={stamp.sec + stamp.nanosec * 1e-9:.3f}"))
            self.get_logger().info(f"t={t:.1f}s fault: {state}")

    def on_points(self, msg):
        if self.t0 is None:
            self.t0 = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
        self.report(msg.header.stamp)
        f = self.active(msg.header.stamp, "lidar")
        if f is None:
            self.pub_points.publish(msg)
        elif f["type"] == "lidar_sparse":
            pts = np.frombuffer(bytes(msg.data), dtype=np.uint8).reshape(-1, msg.point_step)
            xy = pts[:, :8].copy().view(np.float32).reshape(-1, 2)  # x, y are the first two float32 fields
            az = np.degrees(np.arctan2(xy[:, 1], xy[:, 0])) % 360.0
            keep = az >= float(f.get("blocked_deg", 240.0))  # sector [0, blocked_deg) is blocked
            out = PointCloud2(header=msg.header, height=1, width=int(keep.sum()), fields=msg.fields,
                              is_bigendian=msg.is_bigendian, point_step=msg.point_step,
                              row_step=msg.point_step * int(keep.sum()), data=pts[keep].tobytes(),
                              is_dense=msg.is_dense)
            self.pub_points.publish(out)
        # lidar_dropout: nothing published

    def on_image(self, msg):
        if self.t0 is not None:
            self.report(msg.header.stamp)  # announce a new fault on whichever sensor message comes first
        f = self.active(msg.header.stamp, "camera")
        if f is None:
            self.last_good_image = msg
            self.pub_image.publish(msg)
            return
        kind = f["type"]
        if kind == "camera_dropout":
            return
        if kind == "camera_frozen" and self.last_good_image is not None:
            out = Image(header=msg.header, height=self.last_good_image.height, width=self.last_good_image.width,
                        encoding=self.last_good_image.encoding, is_bigendian=0, step=self.last_good_image.step,
                        data=self.last_good_image.data)
            self.pub_image.publish(out)
            return
        img = np.frombuffer(bytes(msg.data), dtype=np.uint8).reshape(msg.height, msg.step)[:, : msg.width * 3]
        img = img.reshape(msg.height, msg.width, 3)
        if kind == "camera_blackout":
            img = np.zeros_like(img)
        elif kind == "camera_blur":
            img = cv2.GaussianBlur(img, (0, 0), float(f.get("sigma", 4.0)))
        out = Image(header=msg.header, height=msg.height, width=msg.width, encoding=msg.encoding, is_bigendian=0,
                    step=msg.width * 3, data=img.tobytes())
        self.pub_image.publish(out)


def main():
    rclpy.init()
    node = FaultInjector()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    node.destroy_node()
    rclpy.try_shutdown()


if __name__ == "__main__":
    main()
