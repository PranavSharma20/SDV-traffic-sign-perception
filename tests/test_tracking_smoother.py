"""Tests for TemporalSignTracker and offline track diagnostics CLI."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

import analyze_tracks
from tracking_smoother import RawDetection, TemporalSignTracker

REPO_ROOT = Path(__file__).resolve().parent.parent


def test_single_frame_false_positive_remains_unconfirmed():
    tracker = TemporalSignTracker(min_hits=2)
    out = tracker.update(0, [RawDetection(track_id=56, class_id=12, confidence=0.82, bbox_xyxy=(0, 0, 10, 10))])
    assert len(out) == 1
    assert out[0].confirmed is False
    assert out[0].ood_warning is False


def test_untracked_negative_id_not_stored():
    tracker = TemporalSignTracker(min_hits=1)
    out = tracker.update(0, [RawDetection(track_id=-1, class_id=1, confidence=0.9, bbox_xyxy=(0, 0, 10, 10))])
    assert out[0].confirmed is False
    assert tracker.active_track_count == 0


def test_hysteresis_suppresses_noisy_class_flip():
    tracker = TemporalSignTracker(window_size=7, min_hits=2, weighting="confidence", switch_hysteresis=0.15)
    seq = [
        (0, 11, 0.85),
        (1, 11, 0.85),
        (2, 28, 0.55),
        (3, 11, 0.80),
        (4, 28, 0.55),
        (5, 28, 0.55),
    ]
    outputs = [
        tracker.update(f, [RawDetection(12, cls_id, conf, (0, 0, 20, 20))])[0].class_id
        for f, cls_id, conf in seq
    ]
    assert outputs[1:] == [11, 11, 11, 11, 11]


def test_stale_track_eviction_and_ood_warning():
    tracker = TemporalSignTracker(min_hits=2, ood_conf_threshold=0.50, max_track_age_frames=5)
    tracker.update(0, [RawDetection(10, 38, 0.35, (0, 0, 10, 10))])
    out = tracker.update(1, [RawDetection(10, 38, 0.36, (0, 0, 10, 10))])
    assert out[0].confirmed is True
    assert out[0].ood_warning is True
    assert tracker.active_track_count == 1

    tracker.update(10, [])
    assert tracker.active_track_count == 0


def test_validation_errors():
    with pytest.raises(ValueError, match="window_size"):
        TemporalSignTracker(window_size=0)
    with pytest.raises(ValueError, match="weighting"):
        TemporalSignTracker(weighting="invalid")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="switch_hysteresis"):
        TemporalSignTracker(switch_hysteresis=1.5)


def test_analyze_tracks_on_real_clip_log():
    payload = json.loads((REPO_ROOT / "outputs" / "clip_tracks_1280.json").read_text(encoding="utf-8"))
    report = analyze_tracks.analyze_tracks_payload(payload)
    assert report["total_frames"] == 240
    assert report["confirmed_detections"] > 0
    flip_ids = {entry["track_id"] for entry in report["class_flip_tracks"]}
    assert 10 in flip_ids
    assert 12 in flip_ids
    text = analyze_tracks.format_report(report)
    assert "Track Diagnostics:" in text
    assert "ID:12" in text
