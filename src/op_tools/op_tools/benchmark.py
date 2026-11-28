"""Run ground-segmentation / clustering methods over SemanticKITTI sequences and score them pooled.

Methods (ground + clustering):
  ours            our ground + our clustering (op_bringup/config/perception.yaml)
  height          z-threshold ground + our clustering
  patchworkpp     Patchwork++ ground (library defaults) + our clustering
  ours+autoware   our ground + PCL Euclidean clustering with Autoware's default parameters
  patchworkpp+autoware
Every method shares the same clustering ROI (max height above ground, max range) and evaluation.
"""
import argparse
import json
import os
import subprocess
import tempfile
from concurrent.futures import ProcessPoolExecutor

from op_tools.eval_lidar import score_frame, summarize

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
SEQ_ROOT = "/storage/group/dataset_mirrors/01_incoming/SemanticKitti/sequences"
RUN_OFFLINE = os.path.join(ROOT, "install/op_core/lib/op_core/run_offline")
PWPP = os.path.join(ROOT, "work/thirdparty/build_pwpp/patchworkpp_runner")
PARAMS = os.path.join(ROOT, "src/op_bringup/config/perception.yaml")
AUTOWARE = os.path.join(ROOT, "src/op_tools/config/autoware_cluster.yaml")
SPLITS = {"train": ["00", "01", "02", "03", "04", "05", "06", "07", "09", "10"], "val": ["08"]}


def merged_params(base, override):
    """perception.yaml with the cluster section of `override` laid over it."""
    import yaml
    with open(base) as f:
        p = yaml.safe_load(f)
    with open(override) as f:
        o = yaml.safe_load(f)
    for node, sec in o.items():
        p.setdefault(node, {"ros__parameters": {}})["ros__parameters"].update(sec.get("ros__parameters") or {})
    fd, path = tempfile.mkstemp(suffix=".yaml")
    with os.fdopen(fd, "w") as f:
        yaml.safe_dump(p, f)
    return path


def run_method(method, seq, out, stride, params, threads, height_threshold):
    vel = os.path.join(SEQ_ROOT, seq, "velodyne")
    ground, cluster = (method.split("+") + ["ours"])[:2]
    cmd = [RUN_OFFLINE, "--velodyne", vel, "--out", out, "--stride", str(stride), "--threads", str(threads)]
    if cluster == "autoware":
        cmd += ["--params", merged_params(params, AUTOWARE), "--cluster", "pcl"]
    else:
        cmd += ["--params", params]
    if ground == "height":
        cmd += ["--ground", "height", "--height_threshold", str(height_threshold)]
    elif ground == "patchworkpp":
        gdir = out + "_pwpp_ground"
        if not os.path.exists(os.path.join(gdir, "timing.csv")):
            subprocess.run([PWPP, vel, gdir, str(stride)], check=True, stderr=subprocess.DEVNULL)
        cmd += ["--ground_from", gdir]
    subprocess.run(cmd, check=True, stderr=subprocess.DEVNULL)


def evaluate(seqs, pred_dirs, workers):
    jobs = []
    for seq, d in zip(seqs, pred_dirs):
        frames = sorted(int(f[:6]) for f in os.listdir(d) if f.endswith(".bin"))
        jobs += [(os.path.join(SEQ_ROOT, seq), d, f) for f in frames]
    with ProcessPoolExecutor(workers) as ex:
        return summarize(list(ex.map(score_frame, jobs, chunksize=16)))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--methods", nargs="+", default=["ours"])
    ap.add_argument("--split", choices=list(SPLITS), default="train")
    ap.add_argument("--stride", type=int, default=10)
    ap.add_argument("--params", default=PARAMS)
    ap.add_argument("--height_threshold", type=float, default=0.25)
    ap.add_argument("--work", default=os.path.join(ROOT, "work/bench"))
    ap.add_argument("--tag", default="")
    ap.add_argument("--threads", type=int, default=32)
    ap.add_argument("--out", help="JSON with one summary per method")
    a = ap.parse_args()
    if a.split == "val" and a.stride != 1:
        raise SystemExit("the held-out sequence is scored on every frame (--stride 1)")
    seqs = SPLITS[a.split]
    results = {}
    for m in a.methods:
        dirs = [os.path.join(a.work, f"{a.split}_s{a.stride}{a.tag}", m, s) for s in seqs]
        for s, d in zip(seqs, dirs):
            run_method(m, s, d, a.stride, a.params, a.threads, a.height_threshold)
        results[m] = evaluate(seqs, dirs, a.threads)
        g, i = results[m]["ground"], results[m]["instances"]
        print(f"{m:24s} ground F1 {g['f1']:.4f} P {g['precision']:.4f} R {g['recall']:.4f} | "
              f"detected {i['detected']:.4f} split {i['split']:.4f} merged {i['merged']:.4f} missed {i['missed']:.4f}"
              f" | phantom/frame {results[m]['phantom_per_frame']:.2f}", flush=True)
    if a.out:
        with open(a.out, "w") as f:
            json.dump(results, f, indent=2)


if __name__ == "__main__":
    main()
