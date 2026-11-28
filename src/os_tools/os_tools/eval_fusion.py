"""Score camera-LiDAR painting (run_offline --classes) against SemanticKITTI labels.

Only points the camera sees are scored (painted != 255); the camera covers roughly the front 90 degrees.

Point level: painted Cityscapes classes and SemanticKITTI labels are both mapped to seven coarse classes
(vehicle, person, two-wheeler, ground, building, vegetation, other); per-class IoU and their mean.

Edges: an object point is an EDGE point if the class mask changes within EDGE_PX pixels of where it
projects. Painting errors there come from LiDAR-camera parallax, the sweep/exposure time offset and mask
boundaries; interior points show the segmentation's own accuracy.

Objects: every SemanticKITTI thing instance that is mostly visible (>= 50 % of its points painted) and was
detected (a cluster with IoU >= 0.5) is classified by its cluster's vote (vehicle / pedestrian / two-wheeler /
background / unknown = too few painted points). Clusters that match no thing instance but are visible are
background structures; calling one of them an object is a false classification.
"""
import argparse
import csv
import json
import os
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor

import cv2
import numpy as np

from os_tools.eval_lidar import MAX_RANGE, MIN_POINTS
from os_tools.semantic_kitti import THING_CLASS, UNLABELED, read_labels, read_scan

COARSE = ["vehicle", "person", "two-wheeler", "ground", "building", "vegetation", "other"]
EDGE_PX = 3
SEQ_ROOT = "/storage/group/dataset_mirrors/01_incoming/SemanticKitti/sequences"

# Cityscapes train id -> coarse (sky -> other: a LiDAR point painted sky is an error)
CS_COARSE = np.full(256, -1, dtype=np.int64)
for c, k in {0: 3, 1: 3, 9: 3, 2: 4, 3: 4, 4: 6, 5: 6, 6: 6, 7: 6, 8: 5, 10: 6, 11: 1, 12: 2, 17: 2, 18: 2,
             13: 0, 14: 0, 15: 0, 16: 0}.items():
    CS_COARSE[c] = k
# SemanticKITTI raw label -> coarse
SK_COARSE = np.full(260, -1, dtype=np.int64)
for labels, k in [((10, 13, 16, 18, 20, 252, 256, 257, 258, 259), 0), ((30, 254), 1),
                  ((11, 15, 31, 32, 253, 255), 2), ((40, 44, 48, 49, 60, 72), 3), ((50,), 4), ((70, 71), 5),
                  ((51, 52, 80, 81, 99), 6)]:
    SK_COARSE[list(labels)] = k
GT_GROUP = {"car": "vehicle", "truck": "vehicle", "other-vehicle": "vehicle", "person": "pedestrian",
            "bicyclist": "two-wheeler", "motorcyclist": "two-wheeler", "bicycle": "two-wheeler",
            "motorcycle": "two-wheeler"}
PRED_GROUP = {0: "background", 1: "vehicle", 2: "pedestrian", 3: "two-wheeler", 255: "unknown"}


def size_rule(length, width, height):
    """LiDAR-only baseline: class from box dimensions alone. Thresholds are typical object sizes, fixed
    before any evaluation (cars/vans/trucks, standing people, bikes seen from any side).
    Must match os_core::size_rule_group (C++), which the object_classifier node uses as its fallback."""
    if 2.5 <= length <= 12.0 and 1.2 <= width <= 3.0 and 1.0 <= height <= 4.0:
        return "vehicle"
    if length <= 1.2 and width <= 1.2 and 1.0 <= height <= 2.2:
        return "pedestrian"
    if 1.2 < length <= 2.5 and width <= 1.2 and 0.8 <= height <= 2.2:
        return "two-wheeler"
    return "background"


def kitti_projection(calib_path):
    calib = {}
    for line in open(calib_path):
        if ":" in line:
            k, v = line.split(":", 1)
            calib[k.strip()] = np.array([float(x) for x in v.split()])
    tr = np.eye(4)
    tr[:3, :4] = calib["Tr"].reshape(3, 4)
    return calib["P2"].reshape(3, 4) @ tr


def score_frame(args):
    seq, pred_dir, cls_dir, frame = args
    sd = os.path.join(SEQ_ROOT, seq)
    scan = read_scan(os.path.join(sd, "velodyne", f"{frame:06d}.bin"))
    sem, inst = read_labels(os.path.join(sd, "labels", f"{frame:06d}.label"))
    pred = np.fromfile(os.path.join(pred_dir, f"{frame:06d}.bin"), dtype=np.int32)
    painted = np.fromfile(os.path.join(pred_dir, f"{frame:06d}.paint.bin"), dtype=np.uint8)
    mask = cv2.imread(os.path.join(cls_dir, f"{frame:06d}.png"), cv2.IMREAD_UNCHANGED)

    vis = (painted != 255) & ~np.isin(sem, UNLABELED)
    gt = SK_COARSE[np.minimum(sem, 259)]
    pr = CS_COARSE[painted]
    ok = vis & (gt >= 0) & (pr >= 0)
    conf = np.zeros((7, 7), dtype=np.int64)
    np.add.at(conf, (gt[ok], pr[ok]), 1)

    # Edge points: mask class changes within EDGE_PX of the projected pixel.
    P = kitti_projection(os.path.join(sd, "calib.txt"))
    uvw = P @ np.c_[scan[:, :3], np.ones(len(scan))].T
    with np.errstate(divide="ignore", invalid="ignore"):
        u = np.round(uvw[0] / uvw[2]).astype(np.int64)
        v = np.round(uvw[1] / uvw[2]).astype(np.int64)
    k = 2 * EDGE_PX + 1
    coarse_mask = CS_COARSE[mask].astype(np.int16)
    lo = cv2.erode(coarse_mask, np.ones((k, k), np.uint8))
    hi = cv2.dilate(coarse_mask, np.ones((k, k), np.uint8))
    edge = np.zeros(len(scan), dtype=bool)
    idx = np.where(ok)[0]
    edge[idx] = lo[v[idx], u[idx]] != hi[v[idx], u[idx]]
    obj = ok & (gt <= 2)
    edges = {"edge_n": int(np.sum(obj & edge)), "edge_ok": int(np.sum(obj & edge & (gt == pr))),
             "interior_n": int(np.sum(obj & ~edge)), "interior_ok": int(np.sum(obj & ~edge & (gt == pr))),
             # background points painted as an object class: where the bleed lands
             "bg_painted_object": int(np.sum(ok & (gt > 2) & (pr <= 2))),
             "bg_painted_object_edge": int(np.sum(ok & (gt > 2) & (pr <= 2) & edge))}

    # Object level.
    boxes = {}
    with open(os.path.join(pred_dir, "boxes.csv")) as f:
        for row in csv.DictReader(f):
            if int(row["frame"]) == frame:
                lidar = size_rule(float(row["length"]), float(row["width"]), float(row["height"]))
                camera = PRED_GROUP[int(row["group"])]
                # As the object_classifier node: too few painted points -> the LiDAR size class.
                boxes[int(row["cluster"])] = (lidar if camera == "unknown" else camera, lidar)
    clusters, csize = np.unique(pred[pred > 0], return_counts=True)
    size_of = dict(zip(clusters.tolist(), csize.tolist()))
    matched_clusters, objects = set(), []
    keys = (sem.astype(np.uint64) << np.uint64(32)) | inst.astype(np.uint64)
    thing = np.isin(sem, list(THING_CLASS)) & (inst > 0)
    for key in np.unique(keys[thing]):
        m = keys == key
        n = int(m.sum())
        if n < MIN_POINTS or float(np.hypot(*scan[m, :2].mean(axis=0))) > MAX_RANGE:
            continue
        ids, cnt = np.unique(pred[m], return_counts=True)
        best, best_iou = None, 0.0
        for c, kk in zip(ids.tolist(), cnt.tolist()):
            if c > 0 and kk / (n + size_of[c] - kk) > best_iou:
                best, best_iou = c, kk / (n + size_of[c] - kk)
        if best is not None:
            matched_clusters.add(best)
        if best_iou < 0.5 or np.mean(painted[m] != 255) < 0.5:
            continue
        objects.append((GT_GROUP[THING_CLASS[int(key >> np.uint64(32))]], *boxes[best]))
    background = []
    for c in clusters.tolist():
        if c in matched_clusters:
            continue
        m = pred == c
        if np.mean(painted[m] != 255) >= 0.5 and np.mean(np.isin(sem[m], list(THING_CLASS))) < 0.1:
            background.append(boxes[c])
    return {"conf": conf, "edges": edges, "objects": objects, "background": background}


def summarize(results):
    conf = sum(r["conf"] for r in results)
    iou = {}
    for i, name in enumerate(COARSE):
        tp, fp, fn = conf[i, i], conf[:, i].sum() - conf[i, i], conf[i, :].sum() - conf[i, i]
        iou[name] = float(tp / max(tp + fp + fn, 1))
    e = Counter()
    for r in results:
        e.update(r["edges"])
    def classification(which):  # which: 1 = camera vote, 2 = LiDAR size rule
        obj = Counter((o[0], o[which]) for r in results for o in r["objects"])
        per_group = {}
        for g in ["vehicle", "pedestrian", "two-wheeler"]:
            n = sum(v for (t, _), v in obj.items() if t == g)
            per_group[g] = {"n": n, **{p: sum(v for (t, q), v in obj.items() if t == g and q == p) / max(n, 1)
                                       for p in ["vehicle", "pedestrian", "two-wheeler", "background", "unknown"]}}
        n_obj = sum(obj.values())
        bg = Counter(b[which - 1] for r in results for b in r["background"])
        n_bg = sum(bg.values())
        recall = {g: per_group[g][g] for g in per_group}
        return {"objects": {"n": n_obj, "accuracy": sum(v for (t, p), v in obj.items() if t == p) / max(n_obj, 1),
                            "mean_class_recall": float(np.mean(list(recall.values()))), "by_class": per_group},
                "background_clusters": {"n": n_bg, **{k: v / max(n_bg, 1) for k, v in sorted(bg.items())}}}

    return {
        "frames": len(results),
        "point_iou": iou, "point_miou": float(np.mean(list(iou.values()))),
        "object_points": {
            "edge_share": e["edge_n"] / max(e["edge_n"] + e["interior_n"], 1),
            "edge_accuracy": e["edge_ok"] / max(e["edge_n"], 1),
            "interior_accuracy": e["interior_ok"] / max(e["interior_n"], 1),
            "background_painted_as_object_at_edge": e["bg_painted_object_edge"] / max(e["bg_painted_object"], 1)},
        "camera": classification(1),
        "lidar_size_rule": classification(2),
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", nargs="+", required=True, help="SEQ:PRED_DIR:CLASS_DIR triples")
    ap.add_argument("--out")
    ap.add_argument("--workers", type=int, default=32)
    a = ap.parse_args()
    jobs = []
    for spec in a.runs:
        seq, pred_dir, cls_dir = spec.split(":")
        frames = sorted(int(f[:6]) for f in os.listdir(pred_dir) if f.endswith(".paint.bin"))
        jobs += [(seq, pred_dir, cls_dir, f) for f in frames]
    with ProcessPoolExecutor(a.workers) as ex:
        s = summarize(list(ex.map(score_frame, jobs, chunksize=8)))
    text = json.dumps(s, indent=2)
    if a.out:
        open(a.out, "w").write(text)
    print(text)


if __name__ == "__main__":
    main()
