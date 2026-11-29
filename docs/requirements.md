# Requirements and verification

Each requirement names how it is verified. Unit and node tests run in CI on every push; the SIL test runs in
CI on a synthetic bag (LiDAR path) and on reference hardware on KITTI sequence 08 with the GPU camera branch
([test_report.md](test_report.md)). Reference hardware: one RTX 4090, 64-core x86 workstation, ROS 2 Jazzy.

| ID | Requirement | Verification | Evidence |
|---|---|---|---|
| REQ-FUNC-01 | Separate ground from obstacle points in a 64-beam LiDAR scan, on flat and sloped roads. | Unit tests; held-out benchmark | `op_core/test/test_ground_segmentation.cpp`; [results](results.md) |
| REQ-FUNC-02 | Group obstacle points into objects by Euclidean connectivity with a range-dependent tolerance, exactly (no approximation). | Unit tests against a brute-force reference (random, dense, fixed and range-adaptive) | `op_core/test/test_clustering.cpp` |
| REQ-FUNC-03 | Fit an oriented 3D box to every object. | Unit tests (L-shapes at six headings; fast search vs exhaustive on 50 noisy shapes) | `op_core/test/test_box_fit.cpp` |
| REQ-FUNC-04 | Publish objects as `autoware_perception_msgs/DetectedObjects` in the sensor frame. | Node test (two cars through real topics) | `op_nodes/test/test_nodes.cpp` |
| REQ-FUNC-05 | Classify objects as vehicle, pedestrian or two-wheeler from the camera's semantic mask projected onto the LiDAR points. | Unit tests; held-out evaluation | `op_core/test/test_painting.cpp`; [results](results.md) |
| REQ-FUNC-06 | Nodes are lifecycle-managed: no output unless active; invalid parameter sets fail `configure`; out-of-range values are rejected. | Node tests | `op_nodes/test/test_nodes.cpp` |
| REQ-FUNC-07 | The ROS stack produces exactly the per-point output of the offline evaluation. | SIL equivalence check, 200 frames | `scripts/sil_equivalence.sh` |
| REQ-FUNC-08 | One parameter file serves the nodes and the offline tools; every parameter has a description and a range. | Unit test of the loader; `ros2 param describe` | `op_core/test/test_params_yaml.cpp`, `op_bringup/config/perception.yaml` |
| REQ-FUNC-10 | An object list is published for every scan received, also while the camera is faulty. | SIL | [test_report.md](test_report.md) |
| REQ-PERF-01 | End-to-end latency (scan in, classified object list out) p99 <= 100 ms at 10 Hz on reference hardware. | SIL on KITTI with the latency probe | [test_report.md](test_report.md) |
| REQ-PERF-02 | Every node reports its processing time (p50, p99) against a budget in `/diagnostics`. | Inspection of `/diagnostics` | `perception.yaml` (`processing_budget_ms`) |
| REQ-SAFE-01 | A blacked-out, blurred or frozen camera is detected within 0.3 s. | SIL with fault injection | [test_report.md](test_report.md) |
| REQ-SAFE-02 | A camera that stops publishing is detected within 0.5 s. | SIL | [test_report.md](test_report.md) |
| REQ-SAFE-03 | A LiDAR that stops publishing is detected within 0.5 s and reported as ERROR. | SIL | [test_report.md](test_report.md) |
| REQ-SAFE-04 | A LiDAR with a blocked sector (fewer than half the usual points) is detected within 0.3 s. | SIL | [test_report.md](test_report.md) |
| REQ-SAFE-05 | Recovery is reported within 1.0 s after a fault ends. | SIL | [test_report.md](test_report.md) |
| REQ-SAFE-06 | No fault is reported on clean data. | SIL | [test_report.md](test_report.md) |
| REQ-SAFE-07 | During a detected camera fault, object classes come from the LiDAR alone (marked with probability 0.3); after recovery, from the camera again. | SIL (GPU run) | [test_report.md](test_report.md) |
| REQ-QUAL-01 | The core library is free of memory errors and undefined behaviour under its tests, with >= 90 % line coverage. | CI: AddressSanitizer + UBSan job, gcovr job | `.github/workflows/ci.yml` (measured: 99 %) |

The thresholds behind REQ-SAFE-01 come from KITTI training images, not from the test data: see [results](results.md),
section "When the camera degrades".
