"""Tests for ROS 2 package metadata parity, path resolution, and launch config."""

from __future__ import annotations

import ast
import importlib.util
import sys
import types
import xml.etree.ElementTree as ET
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
PKG_DIR = REPO_ROOT / "ros2_pkg" / "sdv_sign_perception"


def _load_sign_node_module(monkeypatch):
    """Load sign_perception_node.py with lightweight stubs for ROS 2 / cv2 imports."""
    fake_rclpy = types.ModuleType("rclpy")
    fake_node_mod = types.ModuleType("rclpy.node")
    fake_node_mod.Node = object
    fake_sensor = types.ModuleType("sensor_msgs.msg")
    fake_sensor.Image = object
    fake_vision = types.ModuleType("vision_msgs.msg")
    fake_vision.Detection2D = object
    fake_vision.Detection2DArray = object
    fake_vision.ObjectHypothesisWithPose = object
    fake_cv_bridge = types.ModuleType("cv_bridge")
    fake_cv_bridge.CvBridge = object
    fake_cv2 = types.ModuleType("cv2")

    monkeypatch.setitem(sys.modules, "rclpy", fake_rclpy)
    monkeypatch.setitem(sys.modules, "rclpy.node", fake_node_mod)
    monkeypatch.setitem(sys.modules, "sensor_msgs", types.ModuleType("sensor_msgs"))
    monkeypatch.setitem(sys.modules, "sensor_msgs.msg", fake_sensor)
    monkeypatch.setitem(sys.modules, "vision_msgs", types.ModuleType("vision_msgs"))
    monkeypatch.setitem(sys.modules, "vision_msgs.msg", fake_vision)
    monkeypatch.setitem(sys.modules, "cv_bridge", fake_cv_bridge)
    monkeypatch.setitem(sys.modules, "cv2", fake_cv2)

    mod_path = PKG_DIR / "sdv_sign_perception" / "sign_perception_node.py"
    spec = importlib.util.spec_from_file_location("sdv_sign_node_under_test", mod_path)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_package_xml_matches_setup_py():
    xml_root = ET.parse(PKG_DIR / "package.xml").getroot()
    xml_version = xml_root.findtext("version")
    xml_license = xml_root.findtext("license")
    xml_desc = xml_root.findtext("description")
    maintainer_el = xml_root.find("maintainer")
    assert maintainer_el is not None
    exec_deps = {el.text for el in xml_root.findall("exec_depend")}

    setup_tree = ast.parse((PKG_DIR / "setup.py").read_text(encoding="utf-8"))
    setup_kwargs = {}
    for node in ast.walk(setup_tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "setup":
            for kw in node.keywords:
                if isinstance(kw.value, ast.Constant):
                    setup_kwargs[kw.arg] = kw.value.value

    assert xml_version == setup_kwargs["version"] == "1.0.0"
    assert xml_license == setup_kwargs["license"] == "MIT"
    assert xml_desc == setup_kwargs["description"]
    assert maintainer_el.text == setup_kwargs["maintainer"]
    assert maintainer_el.attrib["email"] == setup_kwargs["maintainer_email"]
    assert "python3-opencv" in exec_deps
    assert "TODO" not in (xml_desc or "")
    assert "TODO" not in (xml_license or "")


def test_resolve_default_asset_prefers_env_var(monkeypatch, tmp_path: Path):
    mod = _load_sign_node_module(monkeypatch)
    target = tmp_path / "outputs" / "clip_tracks_1280.json"
    target.parent.mkdir(parents=True)
    target.write_text("{}", encoding="utf-8")

    monkeypatch.setenv("SDV_PROJECT_ROOT", str(tmp_path))
    resolved = mod.resolve_default_asset("outputs/clip_tracks_1280.json")
    assert Path(resolved) == target


def test_resolve_default_asset_finds_repo_root(monkeypatch):
    mod = _load_sign_node_module(monkeypatch)
    monkeypatch.delenv("SDV_PROJECT_ROOT", raising=False)
    resolved = Path(mod.resolve_default_asset("outputs/clip_tracks_1280.json"))
    assert resolved == REPO_ROOT / "outputs" / "clip_tracks_1280.json"
    assert resolved.is_file()


def test_bbox_xyxy_to_center_size(monkeypatch):
    mod = _load_sign_node_module(monkeypatch)
    cx, cy, sx, sy = mod.bbox_xyxy_to_center_size(10, 20, 50, 80)
    assert (cx, cy, sx, sy) == (30.0, 50.0, 40.0, 60.0)
    assert mod.bbox_xyxy_to_center_size(50, 80, 10, 20) == (30.0, 50.0, 0.0, 0.0)


def test_launch_file_declares_expected_arguments():
    src = (PKG_DIR / "launch" / "sdv_perception.launch.py").read_text(encoding="utf-8")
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
        "loop",
        "publish_image",
        "tracks_json",
        "video_path",
        "confirmed_only",
        "rate_hz",
        "min_confidence",
    } <= declared
