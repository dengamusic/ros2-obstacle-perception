# Results

All numbers are measured on **KITTI sequence 08 (4,071 scans)**, which was held out. Parameters were tuned on
sequences 00–07, 09 and 10, with selection rules fixed before the search. Sequence 08 was scored after the
parameters were frozen. One bug fix followed the freeze; see "Limitations" below. Labels come from
SemanticKITTI.

## Obstacles from the LiDAR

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

## Classes from the camera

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

## When the camera degrades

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

## Fault injection and latency (SIL)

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

