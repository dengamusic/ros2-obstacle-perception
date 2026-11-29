# Design decisions

Why the code is the way it is, with the alternative that was considered. Numbers are from the training
sequences unless marked held-out.

## Architecture

- **Algorithms in a ROS-free library (`op_core`), nodes as thin wrappers.** The same code runs in the nodes,
  the offline evaluation and the unit tests; `scripts/sil_equivalence.sh` checks that the ROS stack's per-point
  output equals the offline output (200/200 frames). Alternative: logic in node callbacks - untestable without
  ROS and impossible to benchmark on 20 000 scans.
- **Lifecycle components in one container with intra-process communication.** Clouds pass between ground
  segmentation and clustering as pointers. Lifecycle states give the health monitor a clean switch: it
  deactivates the segmentation node instead of the classifier needing a "degraded" flag.
- **The LiDAR path never waits for the camera.** The classifier synchronises the two LiDAR outputs exactly
  (same stamp) and takes the newest camera mask within 50 ms; without one it publishes LiDAR-only classes.
  Alternative: a three-way approximate-time synchroniser - it stops publishing entirely when the camera dies.
- **Fast DDS profile with a 64 MB shared-memory segment.** A KITTI cloud is ~2 MB; with the default segment
  it falls back to fragmented UDP and best-effort subscribers lost 20-30 % of messages at 5 Hz in the first SIL
  run. With the profile: 0 lost.

## Algorithms

- **Ground: local plane fits on a concentric polar grid** (seed selection + PCA per bin, after Zermas et al.
  2017 and Patchwork). Planes must be flat (< 10 deg) and continue the inner bin's height (< 0.4 m). Bins whose
  points are nearly a line (one ring arc far away) inherit the inner plane: found by a unit test after the
  freeze; training metrics unchanged (F1 0.9335 -> 0.9334). A second fix (limit the plane's turn between bins)
  was tried and removed: it lowered training F1 to 0.914 because real kerbs and terrain do change slope.
  Compared on the held-out sequence with Patchwork++ (library defaults): see [results](results.md).
- **Clustering: exact Euclidean connectivity, union-find over grid cells.** Cells are small enough
  (tolerance / sqrt 3) that each is connected internally; cells are linked when one point pair is close
  enough, using per-cell bounding boxes to skip or accept pairs without looking at points. 68 -> 30 ms median,
  215 -> 43 ms p99 per scan versus point-level union-find, identical output.
- **Range-dependent tolerance** (0.4 m + 1 cm per m, capped at 0.9 m): a spinning LiDAR's rings spread with
  range, so a fixed tolerance splits far objects. On the training set it detects 83.2 % vs 82.3 % of objects
  with fewer phantom obstacles (6.9 vs 8.0 per scan) than the best fixed tolerance.
- **L-shape boxes, coarse-to-fine heading search** (5 deg, then 1 deg): 7.4 -> 2.5 ms per scan, within one
  step of the exhaustive search on 50 noisy shapes.
- **Parameters were tuned on sequences 00-07, 09, 10 with selection rules fixed before the search**
  (`op_tools/tune.py`); sequence 08 was scored once with the frozen parameters. The ground rule (maximise F1)
  ignored phantom obstacles and doubled them (4.2 -> 8.0 per scan); kept as decided, reported in [results](results.md).

## Camera branch

- **SegFormer-B2 (Cityscapes) in TensorRT, FP16.** 3.1 ms on an RTX 4090 vs 9.8 ms FP32; FP16 changes
  0.036 % of mask pixels and no evaluation metric at three decimals (held-out). TensorRT 10+ builds strongly
  typed networks, so precision is set in the ONNX graph (`models/export_segformer.py --dtype`), not by a flag.
- **Pre- and post-processing on the GPU.** Resize + normalise is one CUDA kernel (0.01 ms); upsampling,
  softmax and argmax are inside the engine; only the 8-bit image goes up and the 8-bit mask comes back.
- **A background vote.** Clusters vote among vehicle, pedestrian, two-wheeler and background, so a wall with
  a few car pixels bled onto it stays background (95.8 % of background structures, held-out).
- **LiDAR-only fallback from box size**, not "unknown": thresholds are typical object sizes, written down
  before evaluation. It is weak (mean class recall 0.58 vs 0.75 with the camera, held-out) but better than a
  broken camera.

## Health monitor

- **Thresholds from data, and the switch point from the task.** On training images: brightness separates a
  blackout cleanly; sharpness is normalised by brightness^2 because plain Laplacian variance scales with
  contrast and flagged dark-but-usable images as blurred. The switch point is where the camera stops helping:
  mean class recall with sigma-2 blur ties the LiDAR fallback (0.61 vs 0.59) and with sigma-4 loses
  (0.47 vs 0.59), so the threshold (0.005) sits between the two distributions. Very dark images (10 %
  brightness) still classify well (0.94 accuracy) and are deliberately NOT treated as faults.
- **The segmenter's own confidence was considered as the health signal and rejected:** its median moves
  only from 0.96 to 0.87 at sigma-4 blur, with heavy overlap; the image statistic separates the cases.
- **Debouncing**: 2 bad frames to declare, 5 good to clear, so single bad frames do not toggle the camera.
- **Times in the SIL test are sensor time.** The Python fault injector queues 1.4 MB images under load;
  measuring in wall time showed physically impossible detection times (two frames in 67 ms). The injector
  and the monitor now tag events with the stamps of the messages that caused them.
- **Latency is measured by a C++ probe**, not by the Python test: Python callback scheduling made the first
  measurement meaningless (p50 1 ms).
