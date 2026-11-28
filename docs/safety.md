# Safety analysis (lightweight)

This is a portfolio project, not a safety case. The tables show how failures were thought through and which
ones are tested; they are not an ISO 26262 or ISO 21448 work product.

## Failure modes (FMEA-style)

| Failure | Effect without handling | Detection | Reaction | Test |
|---|---|---|---|---|
| Camera blacked out or covered | Every object classed as background (camera fusion accuracy 0 %) | Brightness < 2 for 2 frames | Segmentation deactivated; classes from LiDAR box size, probability 0.3 | SIL REQ-SAFE-01, -07 |
| Camera blurred (defocus, water, motion) | Pedestrian and two-wheeler recall collapse (mean class recall 0.47 vs 0.58 LiDAR-only at sigma 4) | Laplacian variance / brightness^2 < 0.005 for 2 frames | As above | SIL REQ-SAFE-01, -07 |
| Camera frozen (driver repeats a frame) | Classes from an outdated image | Mean frame difference < 0.5 grey levels for 2 frames | As above | SIL REQ-SAFE-01 |
| Camera stops publishing | No masks | Object classifier: no mask within 0.05 s of the scan; monitor: 0.3 s timeout | LiDAR-only classes per frame, immediately | SIL REQ-SAFE-02 |
| Camera and LiDAR out of sync | Points painted with the wrong pixels | Classifier uses only masks within 0.05 s of the scan | LiDAR-only classes for that frame | Not injected (gap) |
| Camera-LiDAR extrinsics drift (mount knocked) | Systematic painting errors | **Not detected** | None | Open: needs an online calibration check |
| LiDAR stops publishing | No objects at all | 0.3 s timeout | ERROR in `/diagnostics` (no fallback: LiDAR is the primary sensor; the planner must degrade) | SIL REQ-SAFE-03 |
| LiDAR sector blocked or packets lost | Objects missed in part of the field of view | Point count < 0.5 x median of recent scans for 2 frames | ERROR in `/diagnostics` | SIL REQ-SAFE-04 |
| Processing overload | Late object lists | Per-node p99 vs budget in `/diagnostics`; end-to-end latency tested | WARN | SIL REQ-PERF-01 |
| Stale data (old stamps) | Objects describe the past | Header age > 0.2 s on arrival | Fault reported (camera: fallback) | Not injected (gap) |

## Triggering conditions outside the data (SOTIF-style)

KITTI is daytime, dry, urban and suburban German streets. Nothing here was measured at night, in rain, snow or
fog, with low sun, in tunnels, on steep or banked roads (the ground model assumes slopes under 10 degrees),
with animals or debris, or in dense traffic jams. The segmentation network was trained on Cityscapes
(also German cities, daytime). The measured limits that remain inside the data:

- Pedestrians are classified correctly 57 % of the time with the camera (66 % from box size alone).
- Parked bicycles are found as separate objects only 20 % of the time; they merge with what they lean on.
- About 10 % of objects are merged with a neighbour; about 9 small phantom obstacles per scan, mostly ground
  clutter (kerbs, low vegetation) close to the ground threshold.
- Points at object boundaries in the image are labelled correctly 73 % of the time (98 % inside objects):
  painting errors concentrate at edges.
