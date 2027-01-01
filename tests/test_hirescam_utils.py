"""Tests for Stage 5 HiResCAM CLI helpers, EBPG faithfulness metric, and local smoke test."""

from __future__ import annotations

import os
from pathlib import Path

import pytest

import run_stage5_hirescam


def test_parse_args_single_model_and_custom_layers():
    args = run_stage5_hirescam.parse_args(
        ["--tversky", "", "--frames", "5,15", "--layers", "16,19,22", "--device", "cpu"]
    )
    assert args.tversky == ""
    assert args.frames == (5, 15)
    assert args.layers == (16, 19, 22)
    assert args.device == "cpu"


def test_compute_box_energy_ratio_bounds_and_union():
    np = pytest.importorskip("numpy")

    cam = np.zeros((10, 10), dtype=np.float32)
    cam[2:4, 2:4] = 2.0  # total = 8.0 inside [2,4)x[2,4)
    assert run_stage5_hirescam.compute_box_energy_ratio(cam, []) == 0.0
    assert run_stage5_hirescam.compute_box_energy_ratio(np.zeros((10, 10)), [(0, 0, 5, 5)]) == 0.0
    assert run_stage5_hirescam.compute_box_energy_ratio(cam, [(2, 2, 4, 4)]) == pytest.approx(1.0)
    assert run_stage5_hirescam.compute_box_energy_ratio(cam, [(6, 6, 9, 9)]) == pytest.approx(0.0)
    # Overlapping boxes must NOT double-count above 1.0
    ratio_overlap = run_stage5_hirescam.compute_box_energy_ratio(cam, [(2, 2, 4, 4), (2, 2, 4, 4)])
    assert ratio_overlap == pytest.approx(1.0)


def test_hirescam_end_to_end_smoke_when_assets_available(tmp_path: Path):
    cv2 = pytest.importorskip("cv2")
    pytest.importorskip("torch")
    pytest.importorskip("ultralytics")

    assets_dir = Path(os.environ.get("SDV_ASSETS_DIR", "."))
    base_pt = assets_dir / "best_baseline_y11s_1280.pt"
    tfus_pt = assets_dir / "best_tverskyfusion_y11s_1280.pt"
    video_mp4 = assets_dir / "clip_y11s_1280_tracked.mp4"
    if not (base_pt.is_file() and tfus_pt.is_file() and video_mp4.is_file()):
        pytest.skip("v1.0.0 release assets not present locally")

    out_dir = tmp_path / "gradcam"
    metrics_json = tmp_path / "metrics.json"
    rc = run_stage5_hirescam.main(
        [
            "--baseline",
            str(base_pt),
            "--tversky",
            str(tfus_pt),
            "--video",
            str(video_mp4),
            "--frames",
            "10",
            "--output-dir",
            str(out_dir),
            "--device",
            "cpu",
            "--save-metrics",
            str(metrics_json),
        ]
    )
    assert rc == 0
    assert (out_dir / "hirescam_clip_f010.png").is_file()
    assert metrics_json.is_file()
    img = cv2.imread(str(out_dir / "hirescam_clip_f010.png"))
    assert img is not None and img.shape[1] == 1926
