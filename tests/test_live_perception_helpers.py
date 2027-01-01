"""Tests for ROS 2 live_perception_node helpers, console scripts, and smoother parity."""

from __future__ import annotations

import ast
import importlib.util
import os
import sys
import types
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
PKG_DIR = REPO_ROOT / "ros2_pkg" / "sdv_sign_perception"


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def test_setup_py_registers_live_perception_node():
    src = (PKG_DIR / "setup.py").read_text(encoding="utf-8")
    tree = ast.parse(src)
    assert "live_perception_node = sdv_sign_perception.live_perception_node:main" in src
    assert tree is not None


def test_live_launch_file_declares_expected_args():
    src = (PKG_DIR / "launch" / "sdv_live_perception.launch.py").read_text(encoding="utf-8")
    tree = ast.parse(src)
    declared = set()
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id == "DeclareLaunchArgument"
            and node.args
            and isinstance(node.args[0], ast.Constant)
        ):
            declared.add(node.args[0].value)

    assert {
        "weights",
        "image_topic",
        "device",
        "conf",
        "publish_image",
        "min_confidence",
        "stale_timeout_sec",
    } <= declared


def test_ros2_temporal_smoother_behavior():
    mod = _load_module(
        "sdv_ros2_temporal_smoother",
        PKG_DIR / "sdv_sign_perception" / "temporal_smoother.py",
    )
    tracker = mod.TemporalSignTracker(window_size=7, min_hits=2, switch_hysteresis=0.15)
    out1 = tracker.update(0, [mod.RawDetection(1, 1, 0.9, (0, 0, 10, 10))])
    out2 = tracker.update(1, [mod.RawDetection(1, 1, 0.9, (0, 0, 10, 10))])
    assert out1[0].confirmed is False
    assert out2[0].confirmed is True

    root_smoother = REPO_ROOT / "tracking_smoother.py"
    if root_smoother.is_file():
        root_mod = _load_module("root_tracking_smoother", root_smoother)
        t_root = root_mod.TemporalSignTracker(window_size=7, min_hits=2, switch_hysteresis=0.15)
        r1 = t_root.update(0, [root_mod.RawDetection(1, 1, 0.9, (0, 0, 10, 10))])
        r2 = t_root.update(1, [root_mod.RawDetection(1, 1, 0.9, (0, 0, 10, 10))])
        assert out1[0].class_id == r1[0].class_id
        assert out2[0].confirmed == r2[0].confirmed


def test_build_raw_detections_on_real_checkpoint_when_available(monkeypatch):
    cv2 = pytest.importorskip("cv2")
    ultralytics = pytest.importorskip("ultralytics")

    assets_dir = Path(os.environ.get("SDV_ASSETS_DIR", "."))
    ckpt = assets_dir / "best_baseline_y11s_1280.pt"
    video = assets_dir / "clip_y11s_1280_tracked.mp4"
    if not (ckpt.is_file() and video.is_file()):
        pytest.skip("v1.0.0 release assets not present locally")

    # Stub ROS 2 imports so build_raw_detections runs directly on real YOLO output
    fake_rclpy = types.ModuleType("rclpy")
    fake_node_mod = types.ModuleType("rclpy.node")
    fake_node_mod.Node = object
    fake_qos = types.ModuleType("rclpy.qos")
    fake_qos.HistoryPolicy = types.SimpleNamespace(KEEP_LAST=1)
    fake_qos.QoSProfile = object
    fake_qos.ReliabilityPolicy = types.SimpleNamespace(BEST_EFFORT=1)
    fake_sensor = types.ModuleType("sensor_msgs.msg")
    fake_sensor.Image = object
    fake_vision = types.ModuleType("vision_msgs.msg")
    fake_vision.Detection2D = object
    fake_vision.Detection2DArray = object
    fake_vision.ObjectHypothesisWithPose = object
    fake_cv_bridge = types.ModuleType("cv_bridge")
    fake_cv_bridge.CvBridge = object
    fake_cv_bridge.CvBridgeError = Exception

    pkg_mod = types.ModuleType("sdv_sign_perception")
    smoother_mod = _load_module(
        "sdv_sign_perception.temporal_smoother",
        PKG_DIR / "sdv_sign_perception" / "temporal_smoother.py",
    )

    monkeypatch.setitem(sys.modules, "rclpy", fake_rclpy)
    monkeypatch.setitem(sys.modules, "rclpy.node", fake_node_mod)
    monkeypatch.setitem(sys.modules, "rclpy.qos", fake_qos)
    monkeypatch.setitem(sys.modules, "sensor_msgs", types.ModuleType("sensor_msgs"))
    monkeypatch.setitem(sys.modules, "sensor_msgs.msg", fake_sensor)
    monkeypatch.setitem(sys.modules, "vision_msgs", types.ModuleType("vision_msgs"))
    monkeypatch.setitem(sys.modules, "vision_msgs.msg", fake_vision)
    monkeypatch.setitem(sys.modules, "cv_bridge", fake_cv_bridge)
    monkeypatch.setitem(sys.modules, "sdv_sign_perception", pkg_mod)
    monkeypatch.setitem(sys.modules, "sdv_sign_perception.temporal_smoother", smoother_mod)

    node_mod = _load_module(
        "sdv_live_node_under_test",
        PKG_DIR / "sdv_sign_perception" / "live_perception_node.py",
    )

    cap = cv2.VideoCapture(str(video))
    cap.set(cv2.CAP_PROP_POS_FRAMES, 10)
    ok, frame = cap.read()
    cap.release()
    assert ok

    model = ultralytics.YOLO(str(ckpt))
    res = model.track(source=frame, imgsz=(768, 1280), conf=0.25, device="cpu", persist=True, verbose=False)
    dets = node_mod.build_raw_detections(res[0])
    assert len(dets) >= 1
    assert all(0.0 <= d.confidence <= 1.0 and len(d.bbox_xyxy) == 4 for d in dets)
