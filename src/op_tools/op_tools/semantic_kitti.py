"""SemanticKITTI label conventions used by the evaluation (raw label ids, see semantic-kitti.yaml)."""
import numpy as np

# Ground, following the usual ground-segmentation convention for SemanticKITTI:
# road, parking, sidewalk, other-ground, lane-marking, terrain. Vegetation is NOT ground.
GROUND = (40, 44, 48, 49, 60, 72)
UNLABELED = (0, 1)  # unlabeled, outlier: excluded from every metric

# Countable objects ("things"), mapped to evaluation classes. Moving variants (25x) share the class.
THING_CLASS = {
    10: "car", 252: "car",
    18: "truck", 258: "truck",
    13: "other-vehicle", 16: "other-vehicle", 20: "other-vehicle",
    256: "other-vehicle", 257: "other-vehicle", 259: "other-vehicle",
    30: "person", 254: "person",
    31: "bicyclist", 253: "bicyclist",
    32: "motorcyclist", 255: "motorcyclist",
    11: "bicycle", 15: "motorcycle",
}
MOVING = (252, 253, 254, 255, 256, 257, 258, 259)


def read_labels(path):
    raw = np.fromfile(path, dtype=np.uint32)
    return raw & 0xFFFF, raw >> 16  # semantic, instance


def read_scan(path):
    return np.fromfile(path, dtype=np.float32).reshape(-1, 4)
