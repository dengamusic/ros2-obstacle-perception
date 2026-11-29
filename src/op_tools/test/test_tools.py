"""Unit tests for the evaluation helpers that the reported numbers depend on."""
import numpy as np
import pytest

from op_tools.eval_fusion import kitti_projection, size_rule
from op_tools.semantic_kitti import read_labels, read_scan
from op_tools.sil_report import render


@pytest.mark.parametrize("dims, expected", [
    ((4.5, 1.8, 1.5), "vehicle"),
    ((12.0, 3.0, 4.0), "vehicle"),      # upper bounds are inclusive
    ((12.1, 2.5, 3.5), "background"),
    ((0.6, 0.6, 1.7), "pedestrian"),
    ((0.6, 0.6, 0.9), "background"),    # too low for a person
    ((1.8, 0.7, 1.6), "two-wheeler"),
    ((1.2, 0.7, 1.6), "pedestrian"),    # length 1.2 is still the pedestrian range
    ((30.0, 0.3, 0.3), "background"),
])
def test_size_rule_matches_cpp_table(dims, expected):
    # Must agree with op_core::size_rule_group, the classifier node's fallback.
    assert size_rule(*dims) == expected


def test_read_labels_splits_semantic_and_instance(tmp_path):
    raw = np.array([(7 << 16) | 10, (0 << 16) | 40, (3 << 16) | 252], dtype=np.uint32)
    path = tmp_path / "000000.label"
    raw.tofile(path)
    sem, inst = read_labels(path)
    assert sem.tolist() == [10, 40, 252]
    assert inst.tolist() == [7, 0, 3]


def test_read_scan_shape(tmp_path):
    pts = np.arange(12, dtype=np.float32)
    path = tmp_path / "000000.bin"
    pts.tofile(path)
    scan = read_scan(path)
    assert scan.shape == (3, 4)
    assert scan[2, 3] == 11.0


def test_kitti_projection_composes_p2_and_tr(tmp_path):
    p2 = np.array([[700.0, 0, 600, 40], [0, 700, 180, 0], [0, 0, 1, 0]])
    tr = np.array([[0.0, -1, 0, 0.1], [0, 0, -1, -0.2], [1, 0, 0, -0.3]])
    calib = tmp_path / "calib.txt"
    calib.write_text("P2: " + " ".join(map(str, p2.ravel())) + "\nTr: " + " ".join(map(str, tr.ravel())) + "\n")
    tr4 = np.vstack([tr, [0, 0, 0, 1]])
    np.testing.assert_allclose(kitti_projection(str(calib)), p2 @ tr4)


def test_sil_report_marks_failures():
    result = {
        "camera_branch": False, "perf_enforced": True,
        "requirements": {"REQ-SAFE-01": "pass", "REQ-PERF-01": "fail"},
        "faults": [{"fault": "lidar_dropout", "detected": True, "detection_s": 0.2,
                    "deadline_s": 0.5, "recovery_s": 0.4}],
        "latency_ms": {"n": 10, "p50": 60.0, "p99": 80.0, "max": 90.0},
        "scans_received": 10, "outputs_matched": 10, "output_completeness": 1.0, "false_alarms": [],
    }
    text = "\n".join(render("run.json", result))
    assert "| REQ-SAFE-01 | PASS |" in text
    assert "| REQ-PERF-01 | **FAIL** |" in text
    assert "p99 80.0 ms" in text
