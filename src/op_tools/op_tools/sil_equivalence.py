"""SIL equivalence: the ROS stack, fed a bag, must reproduce run_offline's per-point output exactly.

Reads a bag recorded from /perception/clusters (fields cluster_id, index) and /perception/obstacle_points
(field index), maps each message to its KITTI frame through the stamp, and compares with run_offline's
<frame>.bin for that frame. Exits non-zero on any difference or on missing frames.
"""
import argparse
import os
import sys

import numpy as np
import rosbag2_py
from rclpy.serialization import deserialize_message
from sensor_msgs.msg import PointCloud2
from sensor_msgs_py import point_cloud2

from op_tools.kitti_to_bag import EPOCH


def read_topic(bag, topic):
    r = rosbag2_py.SequentialReader()
    r.open(rosbag2_py.StorageOptions(uri=bag, storage_id="mcap"), rosbag2_py.ConverterOptions("cdr", "cdr"))
    r.set_filter(rosbag2_py.StorageFilter(topics=[topic]))
    while r.has_next():
        _, data, _ = r.read_next()
        yield deserialize_message(data, PointCloud2)


def frame_of(msg, times):
    t = msg.header.stamp.sec - EPOCH + msg.header.stamp.nanosec * 1e-9
    f = int(np.argmin(np.abs(times - t)))
    assert abs(times[f] - t) < 1e-3, f"stamp {t} matches no frame"
    return f


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--bag", required=True, help="recorded output bag")
    ap.add_argument("--offline", required=True, help="run_offline output dir for the same frames")
    ap.add_argument("--times", required=True, help="times.txt of the sequence")
    ap.add_argument("--expect_frames", type=int, required=True)
    a = ap.parse_args()
    times = np.loadtxt(a.times)
    frames, mismatches = set(), 0
    obstacle_sets = {}
    for msg in read_topic(a.bag, "/perception/obstacle_points"):
        idx = point_cloud2.read_points(msg, field_names=["index"])["index"].astype(np.int64)
        obstacle_sets[frame_of(msg, times)] = idx
    for msg in read_topic(a.bag, "/perception/clusters"):
        f = frame_of(msg, times)
        frames.add(f)
        pts = point_cloud2.read_points(msg, field_names=["cluster_id", "index"])
        arr = np.stack([pts["cluster_id"], pts["index"]], axis=1).astype(np.int64)
        off = np.fromfile(os.path.join(a.offline, f"{f:06d}.bin"), dtype=np.int32)
        ros = np.full(off.shape, -1, dtype=np.int64)        # ground / ignored
        ros[obstacle_sets[f]] = 0                            # obstacle, no cluster
        ros[arr[:, 1]] = arr[:, 0]                           # clustered
        ref = np.where(off == -2, -1, off)                   # offline distinguishes ignored; ROS does not
        if not np.array_equal(ros, ref):
            mismatches += 1
            print(f"frame {f}: {np.sum(ros != ref)} points differ", file=sys.stderr)
    print(f"compared {len(frames)} frames, {mismatches} with differences")
    if len(frames) < a.expect_frames or mismatches:
        sys.exit(1)


if __name__ == "__main__":
    main()
