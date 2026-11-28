"""Convert a SemanticKITTI / KITTI odometry sequence into a ROS 2 bag (MCAP).

Topics
  /sensing/lidar/points        sensor_msgs/PointCloud2  frame velodyne   (x, y, z, intensity float32, KITTI order)
  /sensing/camera/image_raw    sensor_msgs/Image        frame camera2    (left colour camera, rectified, bgr8)
  /sensing/camera/camera_info  sensor_msgs/CameraInfo   frame camera2
  /tf_static                   base_link -> velodyne, velodyne -> camera2
  /tf                          odom -> base_link       (SemanticKITTI poses.txt, i.e. SuMa LiDAR odometry)

Frames: velodyne is KITTI's LiDAR frame (x forward, y left, z up). camera2 is the rectified left colour
camera (optical: x right, y down, z forward). The KITTI calibration gives Tr (velodyne -> rectified cam0)
and P2 = K [I | t2] for camera 2; camera2 = cam0_rect shifted by t2, so CameraInfo.P = [K | 0] and the
projection K * (T_cam2_velo * x) reproduces KITTI's P2 * Tr * x exactly.
base_link is the velodyne frame moved down by the nominal sensor height (1.73 m), on the ground.

Timestamps: KITTI odometry has no absolute time; stamps are EPOCH + times.txt (seconds), so frame k of
a sequence is recoverable from the stamp. Scan and image share a stamp (the odometry set is pre-synchronised).
"""
import argparse
import os

import cv2
import numpy as np
import rosbag2_py
from builtin_interfaces.msg import Time
from geometry_msgs.msg import TransformStamped
from rclpy.serialization import serialize_message
from scipy.spatial.transform import Rotation
from sensor_msgs.msg import CameraInfo, Image, PointCloud2, PointField
from tf2_msgs.msg import TFMessage

EPOCH = 1_600_000_000
SENSOR_HEIGHT = 1.73
SEQ_ROOT = "/storage/group/dataset_mirrors/01_incoming/SemanticKitti/sequences"
IMG_ROOT = "/storage/group/dataset_mirrors/kitti_odom_color/data_odometry_color/dataset/sequences"  # original PNGs


def read_calib(path):
    calib = {}
    with open(path) as f:
        for line in f:
            if ":" in line:
                k, v = line.split(":", 1)
                calib[k.strip()] = np.array([float(x) for x in v.split()])
    tr = np.eye(4)
    tr[:3, :4] = calib["Tr"].reshape(3, 4)
    p2 = calib["P2"].reshape(3, 4)
    return tr, p2


def stamp(t):
    sec = int(np.floor(t))
    return Time(sec=EPOCH + sec, nanosec=int(round((t - sec) * 1e9)) % 1_000_000_000)


def to_ns(s):
    return (s.sec * 1_000_000_000) + s.nanosec


def transform(parent, child, T, st):
    m = TransformStamped()
    m.header.frame_id, m.child_frame_id, m.header.stamp = parent, child, st
    m.transform.translation.x, m.transform.translation.y, m.transform.translation.z = (float(v) for v in T[:3, 3])
    q = Rotation.from_matrix(T[:3, :3]).as_quat()  # x, y, z, w
    m.transform.rotation.x, m.transform.rotation.y, m.transform.rotation.z, m.transform.rotation.w = (float(v) for v in q)
    return m


def camera_geometry(tr, p2):
    """T_cam2_velo and K such that K @ (T_cam2_velo @ x) == P2 @ Tr @ x."""
    k = p2[:, :3]
    t2 = np.linalg.solve(k, p2[:, 3])
    t = np.eye(4)
    t[:3, 3] = t2
    return t @ tr, k


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seq", required=True, help="sequence id, e.g. 08")
    ap.add_argument("--out", required=True, help="output bag directory (must not exist)")
    ap.add_argument("--first", type=int, default=0)
    ap.add_argument("--last", type=int, default=-1)
    a = ap.parse_args()

    seq_dir, img_dir = os.path.join(SEQ_ROOT, a.seq), os.path.join(IMG_ROOT, a.seq)
    times = np.loadtxt(os.path.join(seq_dir, "times.txt"))
    poses = np.loadtxt(os.path.join(seq_dir, "poses.txt")).reshape(-1, 3, 4)
    tr, p2 = read_calib(os.path.join(seq_dir, "calib.txt"))
    t_cam2_velo, k = camera_geometry(tr, p2)
    n_scans = len(os.listdir(os.path.join(seq_dir, "velodyne")))
    last = min(n_scans, len(times)) - 1 if a.last < 0 else a.last

    writer = rosbag2_py.SequentialWriter()
    writer.open(rosbag2_py.StorageOptions(uri=a.out, storage_id="mcap"),
                rosbag2_py.ConverterOptions(input_serialization_format="cdr", output_serialization_format="cdr"))
    # /tf_static is replayed latched (transient local), as tf2 listeners expect.
    static_qos = [rosbag2_py._storage.QoS(1).reliable().transient_local()]
    topics = [("/sensing/lidar/points", "sensor_msgs/msg/PointCloud2", []),
              ("/sensing/camera/image_raw", "sensor_msgs/msg/Image", []),
              ("/sensing/camera/camera_info", "sensor_msgs/msg/CameraInfo", []),
              ("/tf", "tf2_msgs/msg/TFMessage", []),
              ("/tf_static", "tf2_msgs/msg/TFMessage", static_qos)]
    for i, (name, typ, qos) in enumerate(topics):
        writer.create_topic(rosbag2_py.TopicMetadata(id=i, name=name, type=typ, serialization_format="cdr",
                                                     offered_qos_profiles=qos))

    base_to_velo = np.eye(4)
    base_to_velo[2, 3] = SENSOR_HEIGHT
    st0 = stamp(times[a.first])
    writer.write("/tf_static", serialize_message(TFMessage(transforms=[
        transform("base_link", "velodyne", base_to_velo, st0),
        transform("velodyne", "camera2", np.linalg.inv(t_cam2_velo), st0)])), to_ns(st0))

    tr_inv = np.linalg.inv(tr)
    fields = [PointField(name=n, offset=4 * i, datatype=PointField.FLOAT32, count=1)
              for i, n in enumerate(("x", "y", "z", "intensity"))]
    for f in range(a.first, last + 1):
        st = stamp(times[f])
        ns = to_ns(st)
        scan = np.fromfile(os.path.join(seq_dir, "velodyne", f"{f:06d}.bin"), dtype=np.float32)
        pc = PointCloud2(height=1, width=scan.size // 4, fields=fields, is_bigendian=False, point_step=16,
                         row_step=scan.size * 4, data=scan.tobytes(), is_dense=True)
        pc.header.stamp, pc.header.frame_id = st, "velodyne"
        writer.write("/sensing/lidar/points", serialize_message(pc), ns)

        bgr = cv2.imread(os.path.join(img_dir, "image_2", f"{f:06d}.png"), cv2.IMREAD_COLOR)
        img = Image(height=bgr.shape[0], width=bgr.shape[1], encoding="bgr8", is_bigendian=0,
                    step=bgr.shape[1] * 3, data=bgr.tobytes())
        img.header.stamp, img.header.frame_id = st, "camera2"
        writer.write("/sensing/camera/image_raw", serialize_message(img), ns)

        info = CameraInfo(height=bgr.shape[0], width=bgr.shape[1], distortion_model="plumb_bob", d=[0.0] * 5)
        info.k = [float(v) for v in k.reshape(-1)]
        info.r = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]
        info.p = [float(v) for v in np.hstack([k, np.zeros((3, 1))]).reshape(-1)]
        info.header.stamp, info.header.frame_id = st, "camera2"
        writer.write("/sensing/camera/camera_info", serialize_message(info), ns)

        pose = np.eye(4)
        pose[:3, :4] = poses[f]
        odom_velo = tr_inv @ pose @ tr  # velodyne pose in the frame-0 velodyne frame
        odom_base = odom_velo @ np.linalg.inv(base_to_velo)
        writer.write("/tf", serialize_message(TFMessage(transforms=[transform("odom", "base_link", odom_base, st)])), ns)
        if (f - a.first) % 200 == 0:
            print(f"frame {f}/{last}", flush=True)
    del writer
    print(f"wrote {a.out}: frames {a.first}..{last}")


if __name__ == "__main__":
    main()
