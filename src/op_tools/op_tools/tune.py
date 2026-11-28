"""Grid search on the TRAINING sequences only (00-07, 09, 10; every 20th frame). Sequence 08 is never read.

Selection rules, fixed before the search:
  stage 1 (ground):     maximise ground F1.
  stage 2 (clustering, on the stage-1 ground): maximise the fraction of object instances detected
                        (IoU >= 0.5), among settings that do not add phantom obstacles over stage 1's
                        default clustering (phantom/frame <= reference + 0.1).
Writes every row to a CSV and prints the winner; copying it into perception.yaml is a manual step.
"""
import argparse
import csv
import itertools
import os

import yaml

from op_tools.benchmark import PARAMS, ROOT, SPLITS, evaluate, run_method


def write_params(base, ground, cluster, path):
    with open(base) as f:
        p = yaml.safe_load(f)
    p["ground_segmentation"]["ros__parameters"].update(ground)
    p["cluster_detector"]["ros__parameters"].update(cluster)
    with open(path, "w") as f:
        yaml.safe_dump(p, f)


def run(tag, ground, cluster, stride, work, threads):
    path = os.path.join(work, f"{tag}.yaml")
    write_params(PARAMS, ground, cluster, path)
    seqs = SPLITS["train"]
    dirs = [os.path.join(work, tag, s) for s in seqs]
    for s, d in zip(seqs, dirs):
        run_method("ours", s, d, stride, path, threads, 0.25)
    return evaluate(seqs, dirs, threads)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stage", type=int, choices=(1, 2), required=True)
    ap.add_argument("--ground", default="{}", help="stage 2: YAML/JSON dict of the chosen ground params")
    ap.add_argument("--stride", type=int, default=20)
    ap.add_argument("--threads", type=int, default=48)
    ap.add_argument("--work", default=os.path.join(ROOT, "work/tune"))
    a = ap.parse_args()
    os.makedirs(a.work, exist_ok=True)
    rows = []
    if a.stage == 1:
        grid = {"plane_distance": [0.1, 0.15, 0.2, 0.25], "seed_threshold": [0.2, 0.4],
                "max_slope_deg": [10.0, 20.0], "max_height_step": [0.2, 0.4]}
        fixed_cluster = {}
    else:
        grid = {"tolerance_min": [0.3, 0.4, 0.5, 0.6, 0.7], "tolerance_per_m": [0.0, 0.01, 0.02]}
        ground = yaml.safe_load(a.ground)
    keys = list(grid)
    for i, vals in enumerate(itertools.product(*grid.values())):
        setting = dict(zip(keys, vals))
        if a.stage == 1:
            g, c = setting, fixed_cluster
        else:
            c = dict(setting)
            c["tolerance_max"] = max(c["tolerance_min"], min(1.5, c["tolerance_min"] + 50 * c["tolerance_per_m"]))
            g = ground
        s = run(f"s{a.stage}_{i:03d}", g, c, a.stride, a.work, a.threads)
        row = {**setting, "ground_f1": s["ground"]["f1"], "ground_p": s["ground"]["precision"],
               "ground_r": s["ground"]["recall"], "detected": s["instances"]["detected"],
               "phantom": s["phantom_per_frame"]}
        rows.append(row)
        print(row, flush=True)
    with open(os.path.join(a.work, f"stage{a.stage}.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    if a.stage == 1:
        best = max(rows, key=lambda r: r["ground_f1"])
    else:
        ref = next(r for r in rows if r["tolerance_min"] == 0.5 and r["tolerance_per_m"] == 0.0)["phantom"]
        best = max((r for r in rows if r["phantom"] <= ref + 0.1), key=lambda r: r["detected"])
    print("BEST", best)


if __name__ == "__main__":
    main()
