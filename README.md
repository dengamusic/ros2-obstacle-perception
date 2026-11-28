# ros2-obstacle-perception

A ROS 2 (Jazzy) camera–LiDAR obstacle perception stack in C++17 with a TensorRT camera branch. It notices
when a sensor fails and falls back to LiDAR alone. Every requirement is checked by a test, including a
software-in-the-loop (SIL) test with injected faults. It is benchmarked against Patchwork++ and Autoware
clustering on held-out SemanticKITTI data.

![Camera view with LiDAR points coloured by class, and the bird's-eye view with boxes; from frame 70 the camera is blacked out and classes come from the LiDAR alone (dashed boxes).](docs/media/demo.gif)

*KITTI sequence 08, never used for tuning. Blue: vehicle, red: pedestrian, orange: two-wheeler. Dashed boxes
carry LiDAR-only classes: outside the camera's view, or while the camera is faulty (frames 70–99 here).*

[Kurzfassung auf Deutsch](docs/kurzfassung_de.md)

## What it does

```
/sensing/lidar/points ──► ground_segmentation ──► cluster_detector ──► /perception/objects (class UNKNOWN)
   PointCloud2, 10 Hz        polar-grid planes       Euclidean + L-shape        │
                                                                                ▼
/sensing/camera/image_raw ──► segmentation (GPU) ──► object_classifier ──► /perception/classified_objects
   Image bgr8                  SegFormer-B2, TRT      paint points, vote        autoware_perception_msgs/
                               FP16, CUDA pre/post    (LiDAR-only fallback)     DetectedObjects
        │                                                   ▲
        └──────────────► health_monitor ── lifecycle: deactivate / activate segmentation
                         camera: blackout, blur, frozen, stale    LiDAR: stale, blocked sector
```

- All nodes are **lifecycle components** in one container with intra-process communication. Parameters are
  declared with descriptions and ranges, and one YAML file serves both the nodes and the offline tools.
- **QoS**: `SensorDataQoS` for clouds and images, reliable for objects and events, transient-local `/tf_static`.
- **Extrinsics come from tf2**, and the camera geometry from `CameraInfo`. Exact-time sync joins the two
  LiDAR outputs.
- The classifier **never blocks on the camera**. It uses the newest mask within 50 ms of the scan, or falls
  back to classes from box size.
- `/diagnostics` reports per-node p50 and p99 processing time against a budget, plus the sensor health.
- A Fast DDS profile carries the ~2 MB point clouds over shared memory. Without it, best-effort subscribers
  lost 20–30 % of the clouds.

## Results

All numbers are measured on **KITTI sequence 08 (4,071 scans)**, which was held out. Parameters were tuned on
sequences 00–07, 09 and 10, with selection rules fixed before the search. Sequence 08 was scored after the
parameters were frozen. One bug fix followed the freeze; it is described under "Limitations". Labels come from
SemanticKITTI.

### Obstacles from the LiDAR

An object counts as **detected** when one cluster covers it with point IoU ≥ 0.5. Objects are the
SemanticKITTI "thing" instances within 50 m with at least 10 points (52,607 objects). **Phantoms** are
clusters made mostly of ground points.

| Ground + clustering | Ground F1 | Detected | Detected < 10 m | Phantoms / scan |
|---|---|---|---|---|
| Height threshold + ours | 0.871 | 56.9 % | 73.3 % | 17.3 |
| Patchwork++ (defaults) + ours | **0.945** | 80.9 % | 74.9 % | 7.5 |
| **Ours + ours** | 0.941 | **81.0 %** | 74.7 % | 9.4 |
| Ours + Autoware `euclidean_cluster` defaults | 0.941 | 65.0 % | **10.7 %** | 7.8 |
| Patchwork++ + Autoware defaults | 0.945 | 64.9 % | 11.1 % | 6.4 |

- **My ground segmentation matches Patchwork++ on objects but not on ground.** Object detection is equal
  (81.0 % vs 80.9 %). Patchwork++ is better on ground F1 (0.945 vs 0.941) and on phantoms (7.5 vs 9.4 per
  scan). The tuning rule maximised ground F1 and ignored phantoms, which doubled them on the training set.
- **Autoware's `euclidean_cluster` default `max_cluster_size: 1000` drops 89 % of objects within 10 m.** A
  nearby car in a full-resolution 64-beam scan has more than 1,000 points. Autoware's default launch uses a
  voxel-grid variant that thins the cloud first, so this concerns that one package's defaults on raw scans.
- **The range-dependent tolerance helps a little.** It grows by 1 cm per metre, capped at 0.9 m. On the
  training set it detects 83.2 % versus 82.3 % for the best fixed tolerance, with fewer phantoms.
- **Clustering stays exact.** A brute-force unit test checks it, and the grid optimisation leaves the
  output unchanged.

### Classes from the camera

Classes are scored on the 15,428 detected objects that are mostly inside the camera's view. "LiDAR only" is
a size rule on the box dimensions, fixed before evaluation; it is also the fallback.

| | Camera (SegFormer-B2 FP16) | LiDAR only (box size) |
|---|---|---|
| Accuracy | **94.0 %** | 47.3 % |
| Mean recall over vehicle, pedestrian and two-wheeler | **0.748** | 0.581 |
| Vehicles | **97.8 %** | 45.1 % |
| Pedestrians | 57.2 % | **66.3 %** |
| Two-wheelers | **69.3 %** | 62.9 % |
| Background structures left as background | **95.8 %** | 69.1 % |

- **The camera helps everything except pedestrians.** Pedestrians are classified better from box size alone.
- **Errors concentrate at object edges.** Points that land within 3 px of a class boundary in the image are
  labelled correctly 72.8 % of the time, against 97.7 % inside objects. 41 % of the background points painted
  as an object lie at such edges, which is where camera–LiDAR parallax and the sweep/exposure time offset bite.
- **FP16 costs no accuracy.** It changes 0.036 % of mask pixels versus FP32, and no metric moves at three
  decimals.

### When the camera degrades

The question here is not "is the image bad?" but "is the camera now worse than having no camera?".

| Camera condition (applied to all 4,071 images) | Mean class recall with the camera | With the LiDAR fallback | Monitor |
|---|---|---|---|
| Clean | **0.748** | 0.581 | no fault |
| 10 % brightness | **0.702** | 0.581 | no fault (correct) |
| Gaussian blur σ = 2 px | 0.594 | 0.581 | no fault (tie) |
| Gaussian blur σ = 4 px | 0.416 | **0.581** | fault → fallback |
| Blackout | 0.000 | **0.581** | fault → fallback |

- **The thresholds come from the training images.** A blackout is brightness below 2. Blur is the Laplacian
  variance divided by brightness² falling below 0.005.
- **Normalising by brightness² matters.** Plain Laplacian variance scales with contrast and flagged
  dark-but-usable images as blurred.
- **The switch point lies between σ = 2 and σ = 4,** where the camera stops beating the fallback.
- **The trade-off:** at σ = 4 the camera still classifies vehicles better (85.5 % vs 45.1 %). The fallback
  gives that up for pedestrians and two-wheelers.
- **The segmenter's own confidence was tested as a health signal and rejected.** Its median drops only from
  0.96 to 0.87 at σ = 4, with heavy overlap between clean and blurred images.

### Fault injection and latency (SIL)

The SIL test `src/op_bringup/test/test_sil.py` runs the real stack in `launch_testing`. A replayed bag passes
through a fault injector, and each requirement is scored automatically
([report](docs/test_report.md), [requirements](docs/requirements.md)). Below: 45 s of sequence 08 with six
injected faults and the GPU camera branch.

| Injected fault | Detected after | Requirement | Recovered after |
|---|---|---|---|
| Camera blackout, blur (σ = 4), frozen frame | 0.10 s | ≤ 0.3 s | 0.42 s |
| Camera stops | 0.24 s | ≤ 0.5 s | 0.42 s |
| LiDAR stops | 0.23 s | ≤ 0.5 s | 0.42 s |
| LiDAR sector blocked (240°) | 0.10 s | ≤ 0.3 s | 0.42 s |

- **All nine requirements pass.**
- **No false alarms**, and an object list for every one of the 438 scans.
- **LiDAR-only classes on 100 % of frames during camera faults**, and camera classes on 99.4 % of clean frames.
- **End-to-end latency, scan in to classified objects out:** p50 64.5 ms and p99 78.8 ms. The requirement is
  p99 ≤ 100 ms. It is measured by a C++ probe in a separate process on an RTX 4090.

| Stage (one CPU thread or the GPU) | p50 | p99 |
|---|---|---|
| Ground segmentation | 10.0 ms | 13.9 ms |
| Clustering | 37.6 ms | 57.0 ms |
| Box fitting | 2.5 ms | 4.3 ms |
| Segmentation: upload, CUDA preprocessing, TensorRT FP16, mask download | 3.8 ms | 4.1 ms |

## How to run

The development image has ROS 2 Jazzy, CUDA 12.9, TensorRT 11 and the Autoware messages. Docker users can
build the same recipe from `docker/ros2_obstacle_perception.def`.

```bash
apptainer build --fakeroot ros2_obstacle_perception.sif docker/ros2_obstacle_perception.def
export OP_SIF=$PWD/ros2_obstacle_perception.sif
scripts/in_container.sh colcon build
scripts/in_container.sh colcon test && scripts/in_container.sh colcon test-result --verbose
```

To build the camera model:

```bash
python models/export_segformer.py --variant b2 --dtype fp16 --out segformer_b2_fp16.onnx   # torch + transformers
scripts/in_container.sh trtexec --onnx=segformer_b2_fp16.onnx --saveEngine=segformer_b2_fp16.engine
```

To replay KITTI through the stack:

```bash
scripts/in_container.sh python3 -m op_tools.kitti_to_bag --seq 08 --out bags/s08 --first 0 --last 449
scripts/in_container.sh ros2 launch op_bringup perception.launch.py camera:=true engine:=$PWD/segformer_b2_fp16.engine
scripts/in_container.sh ros2 bag play bags/s08 --clock
```

To run the SIL test on KITTI with the camera branch:

```bash
SIL_BAG=bags/s08 SIL_CAMERA=true SIL_PERF=true SIL_ENGINE=$PWD/segformer_b2_fp16.engine \
SIL_SCENARIO=src/op_bringup/config/scenarios/full.yaml SIL_OUT=results/sil.json \
  scripts/in_container.sh colcon test --packages-select op_bringup
python3 -m op_tools.sil_report results/sil.json > docs/test_report.md
```

To reproduce the benchmark (training split, then held-out):

```bash
baselines/patchworkpp/build.sh
scripts/in_container.sh bash -c 'cd src/op_tools && python3 -m op_tools.benchmark \
  --methods ours height patchworkpp ours+autoware patchworkpp+autoware --split val --stride 1'
```

## Engineering

```
src/op_core     algorithms, no ROS: ground segmentation, clustering, boxes, painting, image quality
                + run_offline (benchmarks) + GTest (32 tests, 99 % line coverage, ASan/UBSan clean)
src/op_nodes    lifecycle components: ground, clusters, classifier, health monitor, latency probe
src/op_gpu      TensorRT segmenter + CUDA kernels + node (skips itself without CUDA)
src/op_tools    KITTI -> rosbag2, synthetic bag, evaluation, tuning, fault injector, report
src/op_bringup  launch, parameters, Fast DDS profile, fault scenarios, SIL launch test
baselines/      Patchwork++ runner (pinned commit); Autoware parameters
docs/           requirements, test report, safety analysis, design decisions, Kurzfassung
```

- **CI** (`.github/workflows/ci.yml`) runs four jobs:
  - build, unit, node and SIL tests on a synthetic, licence-free bag, without a GPU;
  - AddressSanitizer and UndefinedBehaviorSanitizer;
  - coverage, failing below 90 %;
  - clang-format and clang-tidy.
- **Compiler warnings:** `-Wall -Wextra -Wpedantic -Wshadow -Wconversion -Werror`. They caught a dangling
  reference to a temporary in a parameter helper.
- **[Design decisions](docs/design_decisions.md)** gives the reason behind each choice, and the alternatives
  that were measured and dropped.
- **[Safety analysis](docs/safety.md)** has a failure-mode table (detection, reaction, test) and the
  conditions KITTI does not cover.

## Limitations

- **Daytime only.** KITTI and Cityscapes are dry, daytime, German streets. Night, rain, glare and snow were
  not measured.
- **Some faults are not detected or tested.**
  - Camera–LiDAR extrinsic drift is **not detected**.
  - Time skew and stale stamps are handled but not injected in the SIL test.
- **The SIL timing has a resolution limit.** The SIL runs are 45 s (KITTI) and 30 s (synthetic). Detection
  times are quantised by the 10 Hz frame rate.
- **The LiDAR side has known weak spots.**
  - Pedestrians: 55 % are detected as separate objects.
  - Parked bicycles: 20 %, because they merge with what they lean on.
  - About 9 phantoms per scan, mostly low clutter near the ground threshold.
- **One post-freeze bug fix.** A unit test found that far bins holding one LiDAR ring fit tilted planes. The
  fix rejects near-collinear fits. It left training metrics unchanged (F1 0.9335 → 0.9334), and the held-out
  numbers above include it. Before the fix, held-out results were F1 0.941, 81.1 % detected and 9.0 phantoms
  per scan.
- **Latency is measured on one desktop GPU, not an embedded target.** There is no Jetson build.

## Data and licences

- **Code:** Apache-2.0.
- **KITTI and SemanticKITTI:** CC BY-NC-SA 3.0, not redistributed. CI uses a generated synthetic bag.
- **SegFormer weights** (`nvidia/segformer-b2-finetuned-cityscapes-1024-1024`): marked `license: other` by
  NVIDIA. Check the terms before any commercial use.
- **Patchwork++:** BSD-2-Clause, cloned at a pinned commit by `baselines/patchworkpp/build.sh`.
