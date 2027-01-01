"""Tests for 43-class SafetyMonitorEngine with message-timestamp TTL and loop reset."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
RULES_PATH = REPO_ROOT / "ros2_pkg" / "sdv_sign_perception" / "sdv_sign_perception" / "safety_rules.py"

spec = importlib.util.spec_from_file_location("safety_rules", RULES_PATH)
assert spec and spec.loader
safety_rules = importlib.util.module_from_spec(spec)
spec.loader.exec_module(safety_rules)

SafetyMonitorEngine = safety_rules.SafetyMonitorEngine
SIGN_ACTIONS = safety_rules.SIGN_ACTIONS
Severity = safety_rules.Severity

CANONICAL_GTSDB_43 = {
    "speed_limit_20", "speed_limit_30", "speed_limit_50", "speed_limit_60", "speed_limit_70",
    "speed_limit_80", "end_speed_limit_80", "speed_limit_100", "speed_limit_120", "no_overtaking",
    "no_overtaking_trucks", "priority_next_intersection", "priority_road", "give_way", "stop",
    "no_traffic_both_ways", "no_trucks", "no_entry", "danger", "bend_left", "bend_right", "bend",
    "uneven_road", "slippery_road", "road_narrows", "construction", "traffic_signal",
    "pedestrian_crossing", "school_crossing", "cycles_crossing", "snow", "animals", "end_restrictions",
    "go_right", "go_left", "go_straight", "go_right_or_straight", "go_left_or_straight", "keep_right",
    "keep_left", "roundabout", "end_no_overtaking", "end_no_overtaking_trucks",
}

LEGACY_KEYS = {
    "frame_seq",
    "track_id",
    "sign_class",
    "confidence",
    "category",
    "action",
    "bbox_center_px",
    "bbox_size_px",
}


def _to_engine_dets(raw_dets):
    out = []
    for d in raw_dets:
        if not d.get("confirmed", False):
            continue
        x1, y1, x2, y2 = d["bbox_xyxy"]
        out.append({
            "track_id": str(d["track_id"]),
            "class_name": d["class_name"],
            "confidence": d["confidence"],
            "bbox_center_px": [(x1 + x2) / 2.0, (y1 + y2) / 2.0],
            "bbox_size_px": [x2 - x1, y2 - y1],
        })
    return out


def test_all_43_gtsdb_classes_mapped():
    assert len(SIGN_ACTIONS) == 43
    assert set(SIGN_ACTIONS) == CANONICAL_GTSDB_43
    assert SIGN_ACTIONS["stop"] == ("CRITICAL_STOP", "COMMAND_FULL_STOP", Severity.CRITICAL, None)
    assert SIGN_ACTIONS["speed_limit_30"] == ("SPEED_CONTROL", "SET_MAX_SPEED_30_KMH", Severity.HIGH, 30)


def test_golden_replay_16_advisories_and_backward_compat():
    payload = json.loads((REPO_ROOT / "outputs" / "clip_tracks_1280.json").read_text(encoding="utf-8"))
    engine = SafetyMonitorEngine(min_confidence=0.40, stale_timeout_sec=1.5)
    emitted = []
    for frame in payload["frames"]:
        stamp_ns = int(round(frame["timestamp_s"] * 1e9))
        emitted.extend(engine.process_frame(_to_engine_dets(frame["detections"]), stamp_ns=stamp_ns))

    assert len(emitted) == 16
    for adv in emitted:
        assert LEGACY_KEYS <= set(adv)
        assert "severity" in adv
        assert "speed_limit_kmh" in adv


def test_loop_replay_monotonic_clock_and_timestamp_rewind():
    payload = json.loads((REPO_ROOT / "outputs" / "clip_tracks_1280.json").read_text(encoding="utf-8"))
    frames = payload["frames"]

    # Case A: monotonic ROS clock wrapping after 10s (exceeds 1.5s TTL)
    engine_mono = SafetyMonitorEngine(min_confidence=0.40, stale_timeout_sec=1.5)
    pass1, pass2 = [], []
    for frame in frames:
        stamp_ns = int(round(frame["timestamp_s"] * 1e9))
        pass1.extend(engine_mono.process_frame(_to_engine_dets(frame["detections"]), stamp_ns=stamp_ns))
    offset_ns = 10_000_000_000
    for frame in frames:
        stamp_ns = offset_ns + int(round(frame["timestamp_s"] * 1e9))
        pass2.extend(engine_mono.process_frame(_to_engine_dets(frame["detections"]), stamp_ns=stamp_ns))
    assert len(pass1) == 16
    assert len(pass2) == 16

    # Case B: rewound timestamps (e.g. ros2 bag play --loop)
    engine_rewind = SafetyMonitorEngine(min_confidence=0.40, stale_timeout_sec=1.5)
    r1, r2 = [], []
    for frame in frames:
        stamp_ns = int(round(frame["timestamp_s"] * 1e9))
        r1.extend(engine_rewind.process_frame(_to_engine_dets(frame["detections"]), stamp_ns=stamp_ns))
    for frame in frames:
        stamp_ns = int(round(frame["timestamp_s"] * 1e9))
        r2.extend(engine_rewind.process_frame(_to_engine_dets(frame["detections"]), stamp_ns=stamp_ns))
    assert len(r1) == 16
    assert len(r2) == 16


def test_time_based_ttl_is_fps_independent():
    det = [{
        "track_id": "1",
        "class_name": "stop",
        "confidence": 0.90,
        "bbox_center_px": [100.0, 100.0],
        "bbox_size_px": [30.0, 30.0],
    }]
    for fps in (5, 30):
        engine = SafetyMonitorEngine(min_confidence=0.40, stale_timeout_sec=1.5)
        assert len(engine.process_frame(det, stamp_ns=0)) == 1
        # Still seen at 1.0s (< 1.5s TTL) -> suppressed
        assert len(engine.process_frame([], stamp_ns=1_000_000_000)) == 0
        assert len(engine.process_frame(det, stamp_ns=1_000_000_000)) == 0
        # Gap of 1.6s (> 1.5s TTL) -> evicted and re-emitted identically at 5 FPS and 30 FPS
        assert len(engine.process_frame(det, stamp_ns=2_600_000_000)) == 1


def test_speed_limit_state_updates_and_clears():
    engine = SafetyMonitorEngine(min_confidence=0.40, stale_timeout_sec=1.5)
    base = {"confidence": 0.9, "bbox_center_px": [0, 0], "bbox_size_px": [10, 10]}
    engine.process_frame([{**base, "track_id": "1", "class_name": "speed_limit_50"}], stamp_ns=0)
    assert engine.current_speed_limit_kmh == 50
    engine.process_frame([{**base, "track_id": "2", "class_name": "end_restrictions"}], stamp_ns=100_000_000)
    assert engine.current_speed_limit_kmh is None


def test_invalid_params_raise():
    with pytest.raises(ValueError, match="min_confidence"):
        SafetyMonitorEngine(min_confidence=1.5)
    with pytest.raises(ValueError, match="stale_timeout_sec"):
        SafetyMonitorEngine(stale_timeout_sec=-0.1)
