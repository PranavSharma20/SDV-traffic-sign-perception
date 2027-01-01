"""Integrity tests for committed benchmark, tracking, and ROS 2 bag artifacts."""

import json
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent


def test_stage3_640_results_schema():
    data = json.loads((REPO_ROOT / "stage3_results.json").read_text(encoding="utf-8"))
    for key in ("baseline_y11s_s0", "tversky_y11s_s0"):
        assert key in data
        metrics = data[key]
        assert 0.0 < metrics["mAP50_95"] <= metrics["mAP50"] <= 1.0
        assert 0.0 <= metrics["precision"] <= 1.0
        assert 0.0 <= metrics["recall"] <= 1.0
        assert metrics["inf_ms"] > 0.0
        assert metrics["params"] > 0

    assert len(data["per_class_alpha"]) == 43
    assert len(data["per_class_beta"]) == 43
    assert set(data["per_class_alpha"]) == set(data["per_class_beta"])
    assert data["fusion_alpha"] > 0.0
    assert data["fusion_beta"] > 0.0


def test_stage3_1280_results_schema():
    data = json.loads((REPO_ROOT / "stage3_1280_results.json").read_text(encoding="utf-8"))
    base = data["baseline_y11s_1280"]
    tfus = data["tverskyfusion_y11s_1280"]
    trt = data["tensorrt_t4_fp16"]

    assert tfus["params"] == base["params"] + 2
    assert 0.0 < base["mAP50_95"] <= base["mAP50"] <= 1.0
    assert 0.0 < tfus["mAP50_95"] <= tfus["mAP50"] <= 1.0
    assert 0.0 < trt["mAP50_95"] <= trt["mAP50"] <= 1.0
    assert trt["fps_t4_trt_fp16"] > 0.0
    assert data["fusion_alpha"] > 0.0
    assert data["fusion_beta"] > 0.0


def test_cpu_benchmark_schema():
    data = json.loads(
        (REPO_ROOT / "outputs" / "cpu_benchmark_y11s_1280.json").read_text(encoding="utf-8")
    )
    assert data["imgsz"] == [768, 1280]
    for backend in ("pytorch_cpu", "onnx_cpu", "openvino_cpu"):
        entry = data[backend]
        assert entry["avg_ms"] > 0.0
        assert entry["fps"] > 0.0


def test_clip_tracks_schema_and_counts():
    data = json.loads(
        (REPO_ROOT / "outputs" / "clip_tracks_1280.json").read_text(encoding="utf-8")
    )
    assert data["resolution"] == [1280, 720]
    assert data["fps"] > 0.0
    assert data["total_frames"] == len(data["frames"]) == 240

    for idx, frame in enumerate(data["frames"]):
        assert frame["frame"] == idx
        assert "timestamp_s" in frame
        for det in frame["detections"]:
            assert {"track_id", "class_id", "class_name", "confidence", "confirmed", "bbox_xyxy"} <= set(det)
            assert 0 <= det["class_id"] < 43
            assert 0.0 <= det["confidence"] <= 1.0
            assert len(det["bbox_xyxy"]) == 4


def test_ros2_bag_metadata_declares_expected_topics():
    metadata_text = (
        REPO_ROOT / "outputs" / "ros2_bag_sdv_demo" / "metadata.yaml"
    ).read_text(encoding="utf-8")
    assert "storage_identifier: mcap" in metadata_text
    assert "ros_distro: jazzy" in metadata_text
    assert "/sdv/perception/traffic_signs" in metadata_text
    assert "vision_msgs/msg/Detection2DArray" in metadata_text
    assert "/sdv/planning/sign_advisory" in metadata_text
    assert "std_msgs/msg/String" in metadata_text
    assert "sdv_demo_bag_0.mcap" in metadata_text
    assert (REPO_ROOT / "outputs" / "ros2_bag_sdv_demo" / "sdv_demo_bag_0.mcap").is_file()
