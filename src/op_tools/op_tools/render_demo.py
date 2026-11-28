"""Render the README demo: camera view with painted LiDAR points + bird's-eye view with oriented boxes.

Uses run_offline outputs (same core code as the ROS stack; the SIL equivalence check shows identical
per-point output). Colours: vehicle blue, pedestrian red, two-wheeler orange, other obstacle grey,
ground dark. Frames in --fault_window are shown as the monitor handles a camera blackout: the image is black,
classes come from the LiDAR size rule (dashed boxes), as the object_classifier does in degraded mode.
"""
import argparse
import csv
import os
from collections import defaultdict

import cv2
import numpy as np

from op_tools.eval_fusion import PRED_GROUP, kitti_projection, size_rule

SEQ = "/storage/group/dataset_mirrors/01_incoming/SemanticKitti/sequences"
IMG = "/storage/group/dataset_mirrors/kitti_odom_color/data_odometry_color/dataset/sequences"
COLOR = {"vehicle": (230, 120, 30), "pedestrian": (40, 40, 230), "two-wheeler": (0, 160, 255),
         "background": (170, 170, 170)}  # BGR


def boxes_by_frame(path):
    out = defaultdict(dict)
    for r in csv.DictReader(open(path)):
        out[int(r["frame"])][int(r["cluster"])] = r
    return out


def bev(scan, pred, boxes, cls_of, from_size, size=520, extent=40.0):
    img = np.full((size, size, 3), 18, np.uint8)
    s = size / (2 * extent)
    def px(x, y):
        return int(size / 2 - y * s), int(size / 2 - x * s)  # x forward = up
    keep = (np.abs(scan[:, 0]) < extent) & (np.abs(scan[:, 1]) < extent)
    for (x, y), p in zip(scan[keep, :2], pred[keep]):
        c = (55, 55, 55) if p < 0 else (120, 120, 120) if p == 0 else COLOR[cls_of.get(int(p), "background")]
        u, v = px(x, y)
        img[v, u] = c
    for cid, b in boxes.items():
        cls = cls_of[cid]
        if cls == "background":
            continue
        cx, cy, l, w, yaw = (float(b[k]) for k in ("cx", "cy", "length", "width", "yaw"))
        c, sn = np.cos(yaw), np.sin(yaw)
        corners = [(cx + c * a - sn * bb, cy + sn * a + c * bb) for a, bb in
                   [(l / 2, w / 2), (l / 2, -w / 2), (-l / 2, -w / 2), (-l / 2, w / 2)]]
        pts = [px(x, y) for x, y in corners]
        for i in range(4):
            if from_size[cid]:
                p0, p1 = np.array(pts[i]), np.array(pts[(i + 1) % 4])
                for t in np.linspace(0, 1, 8)[::2]:
                    cv2.line(img, tuple((p0 + (p1 - p0) * t).astype(int)), tuple((p0 + (p1 - p0) * (t + 1 / 7)).astype(int)), COLOR[cls], 2)
            else:
                cv2.line(img, pts[i], pts[(i + 1) % 4], COLOR[cls], 2)
    cv2.circle(img, px(0, 0), 4, (255, 255, 255), -1)
    return img


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seq", default="08")
    ap.add_argument("--pred", required=True, help="run_offline output dir (with --classes)")
    ap.add_argument("--first", type=int, default=0)
    ap.add_argument("--last", type=int, default=150)
    ap.add_argument("--fault_window", type=int, nargs=2, default=(70, 100))
    ap.add_argument("--out", required=True, help="output .gif")
    ap.add_argument("--stride", type=int, default=2)
    ap.add_argument("--scale", type=float, default=0.6)
    a = ap.parse_args()
    P = kitti_projection(os.path.join(SEQ, a.seq, "calib.txt"))
    allboxes = boxes_by_frame(os.path.join(a.pred, "boxes.csv"))
    frames = []
    for f in range(a.first, a.last + 1, a.stride):
        scan = np.fromfile(os.path.join(SEQ, a.seq, "velodyne", f"{f:06d}.bin"), dtype=np.float32).reshape(-1, 4)
        pred = np.fromfile(os.path.join(a.pred, f"{f:06d}.bin"), dtype=np.int32)
        fault = a.fault_window[0] <= f < a.fault_window[1]
        boxes = allboxes.get(f, {})
        cls_of, from_size = {}, {}
        for cid, b in boxes.items():
            lidar = size_rule(float(b["length"]), float(b["width"]), float(b["height"]))
            cam = PRED_GROUP[int(b["group"])]
            from_size[cid] = fault or cam == "unknown"  # outside the image, or camera down: LiDAR size class
            cls_of[cid] = lidar if from_size[cid] else cam
        img = cv2.imread(os.path.join(IMG, a.seq, "image_2", f"{f:06d}.png"))
        if fault:
            img[:] = 0
        uvw = P @ np.c_[scan[:, :3], np.ones(len(scan))].T
        vis = uvw[2] > 0.5
        u = (uvw[0, vis] / uvw[2, vis]).astype(int)
        v = (uvw[1, vis] / uvw[2, vis]).astype(int)
        pv = pred[vis]
        ok = (u >= 0) & (v >= 0) & (u < img.shape[1]) & (v < img.shape[0]) & (pv > 0)
        for uu, vv, p in zip(u[ok], v[ok], pv[ok]):
            cls = cls_of.get(int(p), "background")
            if cls != "background":
                cv2.circle(img, (uu, vv), 2, COLOR[cls], -1)
        cam = cv2.resize(img, (int(img.shape[1] * 520 / img.shape[0] * 0.5), 260))
        top = bev(scan, pred, boxes, cls_of, from_size)
        canvas = np.full((520, cam.shape[1] + 520, 3), 18, np.uint8)
        canvas[:260, :cam.shape[1]] = cam
        canvas[:, cam.shape[1]:] = top
        y = 300
        status = "CAMERA FAULT (blackout) -> LiDAR-only classes" if fault else "camera + LiDAR fusion"
        cv2.putText(canvas, status, (16, y), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (60, 60, 255) if fault else (200, 200, 200), 2)
        for i, (k, c) in enumerate([("vehicle", COLOR["vehicle"]), ("pedestrian", COLOR["pedestrian"]),
                                    ("two-wheeler", COLOR["two-wheeler"])]):
            cv2.circle(canvas, (26, y + 40 + 28 * i), 7, c, -1)
            cv2.putText(canvas, k, (44, y + 46 + 28 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (220, 220, 220), 1)
        cv2.putText(canvas, "solid box: camera class   dashed: LiDAR size class", (16, 470), cv2.FONT_HERSHEY_SIMPLEX,
                    0.5, (150, 150, 150), 1)
        cv2.putText(canvas, f"KITTI seq {a.seq} frame {f} (held out)", (16, 500), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                    (150, 150, 150), 1)
        frames.append(canvas)
    from PIL import Image  # noqa: E402
    frames = [cv2.resize(fr, None, fx=a.scale, fy=a.scale, interpolation=cv2.INTER_AREA) for fr in frames]
    rgb = [Image.fromarray(cv2.cvtColor(fr, cv2.COLOR_BGR2RGB)) for fr in frames]
    # One palette for all frames (built from a mosaic of several), so class colours do not drift between frames.
    mosaic = Image.fromarray(np.vstack([np.asarray(im) for im in rgb[:: max(1, len(rgb) // 6)]]))
    palette = mosaic.quantize(colors=96, method=Image.Quantize.MEDIANCUT)
    ims = [im.quantize(palette=palette, dither=Image.Dither.NONE) for im in rgb]
    ims[0].save(a.out, save_all=True, append_images=ims[1:], duration=100 * a.stride, loop=0, optimize=True)
    print(f"wrote {a.out}: {len(ims)} frames")


if __name__ == "__main__":
    main()
