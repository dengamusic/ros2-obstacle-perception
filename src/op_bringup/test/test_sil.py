"""Software-in-the-loop test: the real stack, a replayed sensor bag and injected faults.

    SIL_BAG       bag to replay (default: a synthetic bag generated into a temp dir - no dataset needed)
    SIL_SCENARIO  fault schedule (default: config/scenarios/lidar_only.yaml)
    SIL_CAMERA    "true" to run the GPU camera branch (needs SIL_ENGINE); CI runs LiDAR-only
    SIL_ENGINE    TensorRT engine for the segmentation node
    SIL_PERF      "true" to enforce the latency requirement (reference hardware only, not on shared CI runners)
    SIL_OUT       where to write the results JSON (default: sil_results.json in the working directory)

The test records, in this process: every scan the stack receives, every object list it publishes, the fault
injector's ground-truth state changes and the health monitor's events. Fault detection and recovery are
timed in SENSOR time (the injector tags the first faulty message's stamp, the monitor the stamp of the frame
that decided), so they do not depend on queueing in the test tools; latency is timed in wall time. After the bag ends, it scores each
requirement (docs/requirements.md) and writes the results; op_tools.sil_report renders them as the test report.
"""
import json
import os
import struct
import tempfile
import threading
import time
import unittest

import launch_testing
import launch_testing.actions
import numpy as np
import pytest
import rclpy
from ament_index_python.packages import get_package_share_directory
from autoware_perception_msgs.msg import DetectedObjects
from launch import LaunchDescription
from launch.actions import ExecuteProcess, IncludeLaunchDescription
from launch.launch_description_sources import PythonLaunchDescriptionSource
from rclpy.qos import QoSProfile, ReliabilityPolicy, qos_profile_sensor_data
from sensor_msgs.msg import PointCloud2
from std_msgs.msg import Float64MultiArray, String

SHARE = get_package_share_directory("op_bringup")
CAMERA = os.environ.get("SIL_CAMERA", "false").lower() == "true"
PERF = os.environ.get("SIL_PERF", "false").lower() == "true"
SCENARIO = os.environ.get("SIL_SCENARIO", os.path.join(SHARE, "config", "scenarios", "lidar_only.yaml"))
OUT = os.environ.get("SIL_OUT", os.path.abspath("sil_results.json"))
FALLBACK_P = 0.3  # object_classifier's probability for LiDAR-only classes
# Fault type -> expected monitor event, and the detection deadline (s) from docs/requirements.md
EXPECTED = {"camera_blackout": ("camera FAULT blackout", 0.3), "camera_blur": ("camera FAULT blur", 0.3),
            "camera_frozen": ("camera FAULT frozen", 0.3), "camera_dropout": ("camera FAULT stale", 0.5),
            "lidar_dropout": ("lidar FAULT stale", 0.5), "lidar_sparse": ("lidar FAULT sparse", 0.3)}
RECOVERY_S = 1.0
RESULTS = {}


def bag_path():
    if os.environ.get("SIL_BAG"):
        return os.environ["SIL_BAG"]
    out = os.path.join(tempfile.mkdtemp(prefix="sil_"), "synthetic")
    from op_tools.make_synthetic_bag import main as make  # noqa: E402
    import sys
    argv, sys.argv = sys.argv, ["make_synthetic_bag", "--out", out, "--seconds", "30"]
    try:
        make()
    finally:
        sys.argv = argv
    return out


@pytest.mark.launch_test
def generate_test_description():
    stack = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(os.path.join(SHARE, "launch", "perception.launch.py")),
        launch_arguments={"camera": str(CAMERA).lower(), "engine": os.environ.get("SIL_ENGINE", ""),
                          "fault_scenario": SCENARIO, "use_sim_time": "true", "latency_probe": "true"}.items())
    play = ExecuteProcess(
        cmd=["ros2", "bag", "play", bag_path(), "--clock", "200", "--delay", "5", "--remap",
             "/sensing/lidar/points:=/raw/lidar/points", "/sensing/camera/image_raw:=/raw/camera/image_raw"],
        name="bag_play", output="screen")
    return LaunchDescription([stack, play, launch_testing.actions.ReadyToTest()]), {"play": play}


class Recorder:
    def __init__(self):
        self.node = rclpy.create_node("sil_recorder")
        self.lock = threading.Lock()
        self.scans, self.outputs, self.events, self.faults, self.latency = {}, {}, [], [], []
        reliable = QoSProfile(depth=100, reliability=ReliabilityPolicy.RELIABLE)
        out_topic = "/perception/classified_objects" if CAMERA else "/perception/objects"
        # Scans are taken serialised (raw=True): deserialising a 2 MB cloud in Python takes long enough to
        # make the input timestamp late and the measured latency too small. The stamp is read from the CDR bytes.
        self.node.create_subscription(PointCloud2, "/sensing/lidar/points", self.on_scan, qos_profile_sensor_data,
                                      raw=True)
        self.node.create_subscription(DetectedObjects, out_topic, self.on_objects, 50)
        self.node.create_subscription(String, "/health_monitor/events", self.on_event, reliable)
        self.node.create_subscription(String, "/fault_injection/state", self.on_fault, reliable)
        self.node.create_subscription(Float64MultiArray, "/latency_probe/latency", self.on_latency, reliable)

    @staticmethod
    def key(stamp):
        return stamp.sec * 1_000_000_000 + stamp.nanosec

    def on_scan(self, raw):
        t = time.monotonic()
        # CDR: 4-byte encapsulation header, then header.stamp as int32 sec, uint32 nanosec (little endian).
        sec, nsec = struct.unpack_from("<iI", raw, 4)
        with self.lock:
            self.scans[sec * 1_000_000_000 + nsec] = t

    def on_objects(self, m):
        t = time.monotonic()
        with self.lock:
            self.outputs[self.key(m.header.stamp)] = (t,
                                                      [o.classification[0].probability for o in m.objects if o.classification])

    @staticmethod
    def split(text):  # "camera FAULT blur t=1600000012.100" -> (1600000012.1, "camera FAULT blur")
        body, _, t = text.rpartition(" t=")
        return float(t), body

    def on_event(self, m):
        with self.lock:
            self.events.append(self.split(m.data))

    def on_latency(self, m):
        with self.lock:
            self.latency.append((m.data[0], m.data[1]))

    def on_fault(self, m):
        with self.lock:
            self.faults.append(self.split(m.data))


def windows(faults, end_time):
    """Fault windows [(type, t_start, t_end)] from the injector's state changes."""
    out = []
    for i, (t, state) in enumerate(faults):
        if state == "none":
            continue
        t_end = faults[i + 1][0] if i + 1 < len(faults) else end_time
        for kind in state.split(","):
            out.append((kind, t, t_end))
    return out


def score(rec, t_end_of_run):
    res = {"camera_branch": CAMERA, "perf_enforced": PERF, "requirements": {}}
    wins = windows(rec.faults, t_end_of_run)
    lidar_faults = [(a, b) for k, a, b in wins if k.startswith("lidar")]
    camera_faults = [(a, b) for k, a, b in wins if k.startswith("camera")]

    # Detection and recovery per fault window.
    detections = []
    for kind, a, b in wins:
        expected, deadline = EXPECTED[kind]
        sensor = kind.split("_")[0]
        hit = next((t for t, e in rec.events if e == expected and t >= a - 0.05), None)
        ok_ev = next((t for t, e in rec.events if e == f"{sensor} OK" and t >= b), None)
        detections.append({"fault": kind, "detected": hit is not None,
                           "detection_s": None if hit is None else round(hit - a, 3), "deadline_s": deadline,
                           "recovery_s": None if ok_ev is None else round(ok_ev - b, 3)})
    res["faults"] = detections
    t0 = rec.faults[0][0] if rec.faults else 0.0
    res["timeline"] = sorted([(round(t - t0, 3), "injector: " + e) for t, e in rec.faults] +
                             [(round(t - t0, 3), "monitor: " + e) for t, e in rec.events])

    # False alarms: FAULT events outside every window (plus recovery grace) of the same sensor.
    false_alarms = []
    for t, e in rec.events:
        if " FAULT " not in e:
            continue
        sensor = e.split()[0]
        if not any(k.startswith(sensor) and a - 0.05 <= t <= b + RECOVERY_S for k, a, b in wins):
            false_alarms.append(e)
    res["false_alarms"] = false_alarms

    # Completeness and latency on scans the stack received.
    matched = [(rec.outputs[k][0] - t_in) for k, t_in in rec.scans.items() if k in rec.outputs]
    res["scans_received"] = len(rec.scans)
    res["outputs_matched"] = len(matched)
    # Latency from the C++ probe (wall time, input topic -> output topic), clean frames only.
    lat = np.array([ms for t, ms in rec.latency
                    if not any(a <= t <= b + RECOVERY_S for a, b in lidar_faults + camera_faults)])
    res["latency_ms"] = {"n": int(lat.size), "p50": float(np.percentile(lat, 50)) if lat.size else None,
                         "p99": float(np.percentile(lat, 99)) if lat.size else None,
                         "max": float(lat.max()) if lat.size else None}

    # Degraded mode (camera branch only): LiDAR-only classes during a detected camera fault, camera classes
    # again after recovery.
    if CAMERA:
        during, after = [], []
        for k, (_, probs) in rec.outputs.items():
            t_out = k * 1e-9  # sensor time of the scan this object list belongs to
            if not probs:
                continue
            fallback = all(abs(p - FALLBACK_P) < 1e-6 for p in probs)
            for d, (kind, a, b) in zip(detections, wins):
                if not kind.startswith("camera") or not d["detected"]:
                    continue
                if a + d["detection_s"] + 0.3 <= t_out <= b:
                    during.append(fallback)
            if not any(a - 0.5 <= t_out <= b + 1.5 for a, b in camera_faults + lidar_faults):
                after.append(not fallback)
        res["fallback_share_during_camera_faults"] = float(np.mean(during)) if during else None
        res["fused_share_when_clean"] = float(np.mean(after)) if after else None

    R = res["requirements"]
    det = {d["fault"]: d for d in detections}
    def detection_req(kinds):
        ds = [det[k] for k in kinds if k in det]
        if not ds:
            return "n/a"
        return "pass" if all(d["detected"] and d["detection_s"] <= d["deadline_s"] for d in ds) else "fail"
    R["REQ-SAFE-01 camera blackout/blur/frozen detected <= 0.3 s"] = detection_req(["camera_blackout", "camera_blur", "camera_frozen"])
    R["REQ-SAFE-02 camera dropout detected <= 0.5 s"] = detection_req(["camera_dropout"])
    R["REQ-SAFE-03 LiDAR dropout detected <= 0.5 s"] = detection_req(["lidar_dropout"])
    R["REQ-SAFE-04 LiDAR sparse (blocked sector) detected <= 0.3 s"] = detection_req(["lidar_sparse"])
    rec_ok = [d["recovery_s"] is not None and d["recovery_s"] <= RECOVERY_S for d in detections]
    R["REQ-SAFE-05 recovery reported <= 1.0 s after fault ends"] = "pass" if rec_ok and all(rec_ok) else ("n/a" if not rec_ok else "fail")
    R["REQ-SAFE-06 no false alarms on clean data"] = "pass" if not false_alarms else "fail"
    if CAMERA:
        fb, fu = res["fallback_share_during_camera_faults"], res["fused_share_when_clean"]
        R["REQ-SAFE-07 LiDAR-only classes during camera faults, camera classes when clean"] = (
            "pass" if fb is not None and fu is not None and fb >= 0.99 and fu >= 0.95 else "fail")
    else:
        R["REQ-SAFE-07 LiDAR-only classes during camera faults, camera classes when clean"] = "n/a"
    complete = res["outputs_matched"] / max(res["scans_received"], 1)
    res["output_completeness"] = complete
    R["REQ-FUNC-10 an object list for every scan received, also during camera faults"] = "pass" if complete >= 0.99 else "fail"
    if PERF and lat.size:
        R["REQ-PERF-01 end-to-end latency p99 <= 100 ms (reference hardware)"] = "pass" if res["latency_ms"]["p99"] <= 100.0 else "fail"
    else:
        R["REQ-PERF-01 end-to-end latency p99 <= 100 ms (reference hardware)"] = "n/a"
    return res


class TestScenario(unittest.TestCase):
    def test_run_scenario(self, proc_info, play):
        rclpy.init()
        rec = Recorder()
        stop = threading.Event()
        def spin():
            ex = rclpy.executors.MultiThreadedExecutor(num_threads=4)
            ex.add_node(rec.node)
            while not stop.is_set():
                ex.spin_once(timeout_sec=0.05)
        th = threading.Thread(target=spin, daemon=True)
        th.start()
        proc_info.assertWaitForShutdown(process=play, timeout=600)
        time.sleep(2.0)  # let the last outputs and recovery events arrive
        stop.set()
        th.join()
        with rec.lock:
            last_stamp = max(rec.scans) * 1e-9 if rec.scans else 0.0
        RESULTS.update(score(rec, last_stamp))
        with open(OUT, "w") as f:
            json.dump(RESULTS, f, indent=2)
        rec.node.destroy_node()
        rclpy.shutdown()


@launch_testing.post_shutdown_test()
class TestRequirements(unittest.TestCase):
    def test_requirements(self):
        self.assertTrue(RESULTS, "scenario produced no results")
        failed = [k for k, v in RESULTS["requirements"].items() if v == "fail"]
        self.assertEqual(failed, [], json.dumps(RESULTS, indent=2))
