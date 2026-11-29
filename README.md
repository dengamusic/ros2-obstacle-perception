# ros2-obstacle-perception

[![ci](https://github.com/dengamusic/ros2-obstacle-perception/actions/workflows/ci.yml/badge.svg)](https://github.com/dengamusic/ros2-obstacle-perception/actions/workflows/ci.yml)

Camera + LiDAR obstacle detection for ROS 2 Jazzy, in C++17 with a TensorRT camera branch. A health monitor
detects sensor faults and switches to LiDAR-only classification. Requirements are verified by a
software-in-the-loop test with injected faults.

![Demo](docs/media/demo.gif)

*KITTI sequence 08 (held out). Blue: vehicle, red: pedestrian, orange: two-wheeler. Dashed boxes use
LiDAR-only classes; the camera is blacked out from frame 70.*

## Pipeline

```
lidar points ──► ground_segmentation ──► cluster_detector ──► objects
                                                                │
camera image ──► segmentation (TensorRT) ──► object_classifier ◄┘ ──► classified objects
      │                                         ▲                    (Autoware DetectedObjects)
      └──► health_monitor ── deactivates segmentation on camera faults
```

All nodes are lifecycle components in one process with intra-process communication. Extrinsics come from
tf2. The classifier never waits for the camera: without a fresh mask it classifies by box size.

## Results

Tuned on SemanticKITTI sequences 00–07, 09, 10; scored once on sequence 08 (4,071 scans).
Full tables: [docs/results.md](docs/results.md).

| LiDAR detection | Ground F1 | Objects detected | Phantoms / scan |
|---|---|---|---|
| Ours | 0.941 | 81.0 % | 9.4 |
| Patchwork++ + our clustering | 0.945 | 80.9 % | 7.5 |
| Ours + Autoware `euclidean_cluster` defaults | 0.941 | 65.0 % | 7.8 |

Autoware's default `max_cluster_size` of 1,000 drops 89 % of objects within 10 m on full-resolution scans.

| Classification | Camera | LiDAR box size |
|---|---|---|
| Accuracy | 94.0 % | 47.3 % |
| Pedestrian recall | 57.2 % | 66.3 % |

The monitor switches to LiDAR-only classes when the camera becomes worse than that fallback (blackout,
strong blur), and keeps the camera for dark or mildly blurred images where it is still better.

SIL test with six injected faults: all 9 requirements pass, faults detected in 0.10–0.24 s, no false alarms,
end-to-end latency p99 78.8 ms on an RTX 4090 ([test report](docs/test_report.md)).

## Build and run

```bash
apptainer build --fakeroot ros2_obstacle_perception.sif docker/ros2_obstacle_perception.def
export OP_SIF=$PWD/ros2_obstacle_perception.sif
scripts/in_container.sh colcon build
scripts/in_container.sh colcon test
```

Camera model and KITTI replay:

```bash
python models/export_segformer.py --variant b2 --dtype fp16 --out segformer_b2_fp16.onnx
scripts/in_container.sh trtexec --onnx=segformer_b2_fp16.onnx --saveEngine=segformer_b2_fp16.engine
scripts/in_container.sh python3 -m op_tools.kitti_to_bag --seq 08 --out bags/s08 --first 0 --last 449
scripts/in_container.sh ros2 launch op_bringup perception.launch.py camera:=true engine:=$PWD/segformer_b2_fp16.engine
scripts/in_container.sh ros2 bag play bags/s08 --clock
```

CI builds and tests without a GPU on a synthetic bag, and runs sanitizers, coverage (≥ 90 %), clang-format
and clang-tidy.

## Layout

```
src/op_core      algorithms without ROS, offline tools, GTest
src/op_nodes     lifecycle nodes: ground, clustering, classifier, health monitor, latency probe
src/op_gpu       TensorRT segmenter and CUDA kernels
src/op_tools     KITTI conversion, evaluation, fault injector, test report
src/op_bringup   launch, parameters, fault scenarios, SIL test
docs/            requirements, results, test report, safety analysis, design decisions
```

## Limitations

Daytime KITTI only. Camera–LiDAR extrinsic drift is not detected. Latency is measured on a desktop GPU, not
an embedded target. More in [docs/results.md](docs/results.md) and [docs/safety.md](docs/safety.md).

## Licences

- Code: [Apache-2.0](LICENSE), Copyright 2026 Nick Deng.
- KITTI and SemanticKITTI (CC BY-NC-SA 3.0) are not included. The demo GIF is made from KITTI sequence 08
  (Geiger et al., 2012; Behley et al., 2019) and is under CC BY-NC-SA 3.0.
- The SegFormer weights (`nvidia/segformer-b2-finetuned-cityscapes-1024-1024`) are not included; they are
  downloaded by `models/export_segformer.py` and are under NVIDIA's SegFormer licence (non-commercial).
- Patchwork++ (BSD-2-Clause) is cloned at build time by `baselines/patchworkpp/build.sh`.

[Kurzfassung auf Deutsch](docs/kurzfassung_de.md)
