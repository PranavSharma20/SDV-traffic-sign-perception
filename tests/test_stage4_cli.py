"""Tests for Stage 4 CLI parsing, percentile timing stats, and short local smoke test."""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

import run_stage4_local


def test_parse_args_defaults_and_overrides():
    args = run_stage4_local.parse_args(
        ["--skip-export", "--runs", "5", "--warmup", "2", "--weighting", "uniform", "--hysteresis", "0.0"]
    )
    assert args.skip_export is True
    assert args.runs == 5
    assert args.warmup == 2
    assert args.weighting == "uniform"
    assert args.hysteresis == 0.0
    assert args.imgsz == [768, 1280]


def test_summarize_timings_percentile_stats():
    summary = run_stage4_local.summarize_timings([100.0, 120.0, 110.0, 200.0, 105.0])
    assert summary["runs"] == 5
    assert summary["min_ms"] == 100.0
    assert summary["max_ms"] == 200.0
    assert summary["median_ms"] == 110.0
    assert summary["mean_ms"] == summary["avg_ms"] == 127.0
    assert summary["p95_ms"] >= summary["median_ms"]
    assert summary["std_ms"] > 0.0
    assert summary["fps"] == pytest.approx(round(1000.0 / 127.0, 2))


def test_summarize_timings_rejects_empty():
    with pytest.raises(ValueError, match="at least one"):
        run_stage4_local.summarize_timings([])


def test_stage4_smoke_benchmark_and_tracking_when_assets_available(tmp_path: Path):
    pytest.importorskip("cv2")
    pytest.importorskip("ultralytics")

    assets_dir = Path(os.environ.get("SDV_ASSETS_DIR", "."))
    base_pt = assets_dir / "best_baseline_y11s_1280.pt"
    video_mp4 = assets_dir / "clip_y11s_1280_tracked.mp4"
    if not (base_pt.is_file() and video_mp4.is_file()):
        pytest.skip("v1.0.0 release assets not present locally")

    out_dir = tmp_path / "out"
    rc = run_stage4_local.main(
        [
            "--weights",
            str(base_pt),
            "--video",
            str(video_mp4),
            "--out-dir",
            str(out_dir),
            "--skip-export",
            "--warmup",
            "1",
            "--runs",
            "2",
            "--max-frames",
            "3",
        ]
    )
    assert rc == 0
    bench = json.loads((out_dir / f"cpu_benchmark_{base_pt.stem}.json").read_text(encoding="utf-8"))
    assert bench["pytorch_cpu"]["runs"] == 2
    assert bench["steady_state_tracking"]["total_frames"] == 3
    tracks = json.loads((out_dir / f"{video_mp4.stem}_{base_pt.stem}_tracks.json").read_text(encoding="utf-8"))
    assert tracks["total_frames"] == 3
    for frame in tracks["frames"]:
        for det in frame["detections"]:
            assert "raw_class_id" in det
            assert "ood_warning" in det
