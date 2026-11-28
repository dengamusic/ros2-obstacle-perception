"""Score run_offline output against SemanticKITTI labels.

Ground segmentation: precision / recall / F1 / IoU of the ground class, over labelled points in the
evaluated range (2.7-80 m; the ego vehicle and points beyond the grid are excluded for every method).

Obstacle instances: every SemanticKITTI "thing" instance with >= MIN_POINTS points whose centroid is
within MAX_RANGE m is scored against the clusters. It is DETECTED if some cluster has point IoU >= 0.5.
Otherwise it is SPLIT (>= 2 clusters each hold >= 20 % of it), MERGED (one cluster holds >= 50 % of it
but also too many other points) or MISSED (lost to ground segmentation or filters).

Phantom obstacles: clusters whose points are mostly (>= 50 %) labelled ground; a downstream planner would
brake for them.
"""
import argparse
import json
import os
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from op_tools.semantic_kitti import GROUND, THING_CLASS, UNLABELED, read_labels, read_scan

MIN_POINTS = 10
MAX_RANGE = 50.0
DIST_BINS = (0, 10, 20, 30, 50)
EVAL_RMIN, EVAL_RMAX = 2.7, 80.0


def score_frame(args):
    seq_dir, pred_dir, frame = args
    scan = read_scan(os.path.join(seq_dir, "velodyne", f"{frame:06d}.bin"))
    sem, inst = read_labels(os.path.join(seq_dir, "labels", f"{frame:06d}.label"))
    pred = np.fromfile(os.path.join(pred_dir, f"{frame:06d}.bin"), dtype=np.int32)
    assert pred.shape[0] == sem.shape[0], f"frame {frame}: {pred.shape[0]} predictions vs {sem.shape[0]} labels"

    r = np.hypot(scan[:, 0], scan[:, 1])
    valid = (r >= EVAL_RMIN) & (r < EVAL_RMAX) & ~np.isin(sem, UNLABELED)
    gt_ground = np.isin(sem, GROUND)
    pr_ground = pred == -1
    out = {
        "tp": int(np.sum(valid & gt_ground & pr_ground)),
        "fp": int(np.sum(valid & ~gt_ground & pr_ground)),
        "fn": int(np.sum(valid & gt_ground & ~pr_ground)),
        "instances": [],
    }

    clusters, csize = np.unique(pred[pred > 0], return_counts=True)
    size_of = dict(zip(clusters.tolist(), csize.tolist()))
    # Phantom clusters: mostly ground points.
    phantom = 0
    for c in clusters:
        m = pred == c
        lab = ~np.isin(sem[m], UNLABELED)
        if lab.sum() and np.mean(gt_ground[m][lab]) >= 0.5:
            phantom += 1
    out["clusters"] = int(len(clusters))
    out["phantom"] = phantom

    thing = np.isin(sem, list(THING_CLASS)) & (inst > 0)
    keys = (sem.astype(np.uint64) << np.uint64(32)) | inst.astype(np.uint64)
    for key in np.unique(keys[thing]):
        m = keys == key
        n = int(m.sum())
        cen = scan[m, :2].mean(axis=0)
        dist = float(np.hypot(*cen))
        if n < MIN_POINTS or dist > MAX_RANGE:
            continue
        ids, cnt = np.unique(pred[m], return_counts=True)
        best_iou, shares = 0.0, []
        for c, k in zip(ids.tolist(), cnt.tolist()):
            if c <= 0:
                continue
            shares.append(k / n)
            best_iou = max(best_iou, k / (n + size_of[c] - k))
        if best_iou >= 0.5:
            status = "detected"
        elif sum(s >= 0.2 for s in shares) >= 2:
            status = "split"
        elif shares and max(shares) >= 0.5:
            status = "merged"
        else:
            status = "missed"
        out["instances"].append({
            "cls": THING_CLASS[int(key >> np.uint64(32))], "dist": dist, "points": n,
            "iou": best_iou, "status": status,
        })
    return out


def summarize(results):
    tp = sum(r["tp"] for r in results)
    fp = sum(r["fp"] for r in results)
    fn = sum(r["fn"] for r in results)
    prec, rec = tp / max(tp + fp, 1), tp / max(tp + fn, 1)
    summary = {
        "frames": len(results),
        "ground": {"precision": prec, "recall": rec, "f1": 2 * prec * rec / max(prec + rec, 1e-12),
                   "iou": tp / max(tp + fp + fn, 1)},
        "clusters_per_frame": float(np.mean([r["clusters"] for r in results])),
        "phantom_per_frame": float(np.mean([r["phantom"] for r in results])),
    }
    inst = [i for r in results for i in r["instances"]]
    def rate(sel):
        return {"n": len(sel), **{s: (sum(i["status"] == s for i in sel) / len(sel) if sel else float("nan"))
                                  for s in ("detected", "split", "merged", "missed")}}
    summary["instances"] = rate(inst)
    by_cls = defaultdict(list)
    for i in inst:
        by_cls[i["cls"]].append(i)
    summary["by_class"] = {c: rate(v) for c, v in sorted(by_cls.items())}
    summary["by_distance"] = {}
    for lo, hi in zip(DIST_BINS[:-1], DIST_BINS[1:]):
        summary["by_distance"][f"{lo}-{hi}m"] = rate([i for i in inst if lo <= i["dist"] < hi])
    return summary


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seq_dir", required=True, help="SemanticKITTI sequence dir (velodyne/, labels/)")
    ap.add_argument("--pred", required=True, help="run_offline output dir")
    ap.add_argument("--out", help="write summary JSON here")
    ap.add_argument("--workers", type=int, default=16)
    a = ap.parse_args()
    frames = sorted(int(f[:6]) for f in os.listdir(a.pred) if f.endswith(".bin"))
    with ProcessPoolExecutor(a.workers) as ex:
        results = list(ex.map(score_frame, [(a.seq_dir, a.pred, f) for f in frames], chunksize=8))
    s = summarize(results)
    text = json.dumps(s, indent=2)
    if a.out:
        with open(a.out, "w") as f:
            f.write(text)
    print(text)


if __name__ == "__main__":
    main()
