"""Synthetic sensor bag for CI (no dataset needed, licence-free): 10 Hz LiDAR + camera, same topics, frames
and calibration conventions as kitti_to_bag.py.

Scene: flat ground seen as 64 rings, three cars and a pedestrian moving at constant velocity, a wall.
Camera: a textured image that drifts a few pixels per frame (sharp, never frozen), KITTI-like intrinsics.
"""
import argparse

import numpy as np
import rosbag2_py
from rclpy.serialization import serialize_message
from sensor_msgs.msg import CameraInfo, Image, PointCloud2, PointField
from tf2_msgs.msg import TFMessage

from op_tools.kitti_to_bag import EPOCH, SENSOR_HEIGHT, stamp, to_ns, transform

W, H = 1242, 375
K = np.array([[707.0, 0, 601.9], [0, 707.0, 183.1], [0, 0, 1]])
# camera2 (optical) <- velodyne: x_cam = -y_velo, y_cam = -z_velo, z_cam = x_velo, camera 0.27 m ahead, 0.08 m down
T_CAM_VELO = np.array([[0, -1, 0, 0], [0, 0, -1, -0.08], [1, 0, 0, -0.27], [0, 0, 0, 1]], dtype=float)
OBJECTS = [  # (x0, y0, vx, vy, length, width, height)
    (12.0, 3.5, 2.0, 0.0, 4.5, 1.8, 1.5),
    (25.0, -3.0, -3.0, 0.0, 4.2, 1.8, 1.6),
    (-15.0, 6.0, 0.0, 0.5, 4.5, 1.9, 1.5),
    (9.0, -6.0, 0.0, 0.8, 0.6, 0.6, 1.75),  # pedestrian
]


def lidar_scan(t, rng):
    elev = np.radians(np.linspace(-24.8, 2.0, 64))
    az = np.radians(np.arange(0, 360, 0.4))
    pts = []
    for e in elev[elev < -0.02]:  # rings that hit the ground
        r = SENSOR_HEIGHT / np.tan(-e)
        if r > 70:
            continue
        pts.append(np.c_[r * np.cos(az), r * np.sin(az), np.full_like(az, -SENSOR_HEIGHT)])
    ground = np.vstack(pts)
    clouds = [ground]
    for x0, y0, vx, vy, l, w, h in OBJECTS:  # box surfaces (sides + roof), on the ground
        cx, cy = x0 + vx * t, y0 + vy * t
        u, v, z = np.meshgrid(np.arange(-l / 2, l / 2, 0.1), np.arange(-w / 2, w / 2, 0.1), np.arange(0.2, h, 0.1))
        side = (np.isclose(np.abs(u), l / 2 - 0.05, atol=0.06)) | (np.isclose(np.abs(v), w / 2 - 0.05, atol=0.06))
        roof = z > h - 0.11
        keep = side | roof
        clouds.append(np.c_[cx + u[keep], cy + v[keep], z[keep] - SENSOR_HEIGHT])
    wx = np.arange(-30, 30, 0.1)
    wz = np.arange(0, 3, 0.15)
    gx, gz = np.meshgrid(wx, wz)
    clouds.append(np.c_[gx.ravel(), np.full(gx.size, 20.0), gz.ravel() - SENSOR_HEIGHT])  # wall at y = 20 m
    # Occlusion: drop every point that lies behind a nearer object point in (almost) the same direction,
    # approximated per 0.4 deg azimuth x 0.5 deg elevation cell (a LiDAR sees only the first return).
    xyz = np.vstack(clouds)
    rng_ = np.linalg.norm(xyz, axis=1)
    az_bin = np.floor(np.degrees(np.arctan2(xyz[:, 1], xyz[:, 0])) / 0.4).astype(np.int64)
    el_bin = np.floor(np.degrees(np.arcsin(xyz[:, 2] / rng_)) / 0.5).astype(np.int64)
    key = az_bin * 1000 + el_bin
    order = np.lexsort((rng_, key))
    first = np.ones(len(order), dtype=bool)
    first[1:] = key[order][1:] != key[order][:-1]
    nearest = np.zeros(len(xyz))
    nearest[order] = np.maximum.accumulate(np.where(first, np.arange(len(order)), 0))
    keep = rng_ <= rng_[order][nearest.astype(np.int64)] + 0.5  # within 0.5 m of the first return in the cell
    xyz = xyz[keep]
    xyz += rng.normal(0, 0.01, xyz.shape)
    inten = rng.uniform(0, 1, (len(xyz), 1))
    return np.hstack([xyz, inten]).astype(np.float32)


def camera_image(k, base):
    return np.roll(base, 3 * k, axis=1)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seconds", type=float, default=30.0)
    a = ap.parse_args()
    rng = np.random.default_rng(0)
    tex = rng.integers(0, 255, (H // 4, W // 4, 3), dtype=np.uint8)
    base = np.repeat(np.repeat(tex, 4, axis=0), 4, axis=1)
    base = np.pad(base, ((0, H - base.shape[0]), (0, W - base.shape[1]), (0, 0)), mode="edge")

    writer = rosbag2_py.SequentialWriter()
    writer.open(rosbag2_py.StorageOptions(uri=a.out, storage_id="mcap"),
                rosbag2_py.ConverterOptions(input_serialization_format="cdr", output_serialization_format="cdr"))
    static_qos = [rosbag2_py._storage.QoS(1).reliable().transient_local()]
    for i, (name, typ, qos) in enumerate([("/sensing/lidar/points", "sensor_msgs/msg/PointCloud2", []),
                                          ("/sensing/camera/image_raw", "sensor_msgs/msg/Image", []),
                                          ("/sensing/camera/camera_info", "sensor_msgs/msg/CameraInfo", []),
                                          ("/tf", "tf2_msgs/msg/TFMessage", []),
                                          ("/tf_static", "tf2_msgs/msg/TFMessage", static_qos)]):
        writer.create_topic(rosbag2_py.TopicMetadata(id=i, name=name, type=typ, serialization_format="cdr",
                                                     offered_qos_profiles=qos))
    base_to_velo = np.eye(4)
    base_to_velo[2, 3] = SENSOR_HEIGHT
    st0 = stamp(0.0)
    writer.write("/tf_static", serialize_message(TFMessage(transforms=[
        transform("base_link", "velodyne", base_to_velo, st0),
        transform("velodyne", "camera2", np.linalg.inv(T_CAM_VELO), st0)])), to_ns(st0))
    fields = [PointField(name=n, offset=4 * i, datatype=PointField.FLOAT32, count=1)
              for i, n in enumerate(("x", "y", "z", "intensity"))]
    n = int(a.seconds * 10)
    for k in range(n):
        t = 0.1 * k
        st = stamp(t)
        ns = to_ns(st)
        scan = lidar_scan(t, rng)
        pc = PointCloud2(height=1, width=len(scan), fields=fields, is_bigendian=False, point_step=16,
                         row_step=16 * len(scan), data=scan.tobytes(), is_dense=True)
        pc.header.stamp, pc.header.frame_id = st, "velodyne"
        writer.write("/sensing/lidar/points", serialize_message(pc), ns)
        img = camera_image(k, base)
        im = Image(height=H, width=W, encoding="bgr8", is_bigendian=0, step=W * 3, data=img.tobytes())
        im.header.stamp, im.header.frame_id = st, "camera2"
        writer.write("/sensing/camera/image_raw", serialize_message(im), ns)
        info = CameraInfo(height=H, width=W, distortion_model="plumb_bob", d=[0.0] * 5)
        info.k = [float(v) for v in K.reshape(-1)]
        info.r = [1.0, 0, 0, 0, 1.0, 0, 0, 0, 1.0]
        info.p = [float(v) for v in np.hstack([K, np.zeros((3, 1))]).reshape(-1)]
        info.header.stamp, info.header.frame_id = st, "camera2"
        writer.write("/sensing/camera/camera_info", serialize_message(info), ns)
        odom = np.eye(4)
        odom[0, 3] = 5.0 * t
        writer.write("/tf", serialize_message(TFMessage(transforms=[transform("odom", "base_link", odom, st)])), ns)
    del writer
    print(f"wrote {a.out}: {n} frames")


if __name__ == "__main__":
    main()
