"""Tests for canonical GTSDB taxonomy and hardened data prep helpers."""

from __future__ import annotations

import zlib
from pathlib import Path

import pytest

import fetch_test_gt
import gtsdb_classes
import prepare_gtsdb


def test_gtsdb_taxonomy_invariants():
    assert gtsdb_classes.NUM_CLASSES == 43
    assert len(gtsdb_classes.GTSDB_NAMES) == 43
    assert len(set(gtsdb_classes.GTSDB_NAMES)) == 43
    assert len(gtsdb_classes.CLASS_NAME_TO_ID) == 43
    assert set(gtsdb_classes.CLASS_GROUPS) == set(gtsdb_classes.GTSDB_NAMES)
    assert gtsdb_classes.SPEED_LIMIT_KMH["speed_limit_30"] == 30
    assert "end_speed_limit_80" not in gtsdb_classes.SPEED_LIMIT_KMH
    assert prepare_gtsdb.NAMES == list(gtsdb_classes.GTSDB_NAMES)


def test_parse_gt_line_valid_and_invalid():
    fname, box = prepare_gtsdb.parse_gt_line("00001.ppm;10;20;60;70;1")
    assert fname == "00001.ppm"
    assert box == (10, 20, 60, 70, 1)

    with pytest.raises(ValueError, match="6 semicolon-separated fields"):
        prepare_gtsdb.parse_gt_line("00001.ppm;10;20;60")

    with pytest.raises(ValueError, match="Non-integer"):
        prepare_gtsdb.parse_gt_line("00001.ppm;10;abc;60;70;1")

    with pytest.raises(ValueError, match="out of valid range"):
        prepare_gtsdb.parse_gt_line("00001.ppm;10;20;60;70;43")

    with pytest.raises(ValueError, match="out of valid range"):
        prepare_gtsdb.parse_gt_line("00001.ppm;10;20;60;70;-1")


def test_box_to_yolo_clamping_and_degenerate():
    cx, cy, bw, bh = prepare_gtsdb.box_to_yolo(-10, 0, 50, 100, width=100, height=200)
    assert cx == pytest.approx(0.25)
    assert cy == pytest.approx(0.25)
    assert bw == pytest.approx(0.5)
    assert bh == pytest.approx(0.5)

    assert prepare_gtsdb.box_to_yolo(50, 50, 50, 60, width=100, height=100) is None
    assert prepare_gtsdb.box_to_yolo(10, 10, 20, 20, width=0, height=100) is None


def test_read_gt_deduplicates_and_reports_lineno(tmp_path: Path):
    gt_file = tmp_path / "gt.txt"
    gt_file.write_text("00000.ppm;1;2;10;20;5\n00000.ppm;1;2;10;20;5\n\n", encoding="utf-8")
    parsed = prepare_gtsdb.read_gt([gt_file])
    assert parsed == {"00000.ppm": [(1, 2, 10, 20, 5)]}

    bad_file = tmp_path / "bad_gt.txt"
    bad_file.write_text("00000.ppm;1;2;10;20;5\n00001.ppm;1;2;10;20;99\n", encoding="utf-8")
    with pytest.raises(ValueError, match=":2:"):
        prepare_gtsdb.read_gt([bad_file])


def test_split_train_val_deterministic_and_stratified():
    imgs = [Path(f"{i:05d}.ppm") for i in range(20)]
    gt = {
        "00000.ppm": [(0, 0, 10, 10, 19)],
        "00001.ppm": [(0, 0, 10, 10, 19)],
    }
    for i in range(2, 20):
        gt[f"{i:05d}.ppm"] = [(0, 0, 10, 10, 1)]

    tr1, va1 = prepare_gtsdb.split_train_val(imgs, gt, val_frac=0.2, seed=0, stratify=False)
    tr2, va2 = prepare_gtsdb.split_train_val(imgs, gt, val_frac=0.2, seed=0, stratify=False)
    assert tr1 == tr2 and va1 == va2
    assert len(tr1) == 16 and len(va1) == 4

    tr_s, va_s = prepare_gtsdb.split_train_val(imgs, gt, val_frac=0.2, seed=0, stratify=True)
    assert len(tr_s) == 16 and len(va_s) == 4
    train_classes = {b[4] for p in tr_s for b in gt.get(p.name, [])}
    assert 19 in train_classes and 1 in train_classes


def test_fetch_test_gt_index_and_crc_matching(tmp_path: Path):
    payload_a = b"fake-ppm-image-a"
    payload_b = b"fake-ppm-image-b"
    (tmp_path / "00000.ppm").write_bytes(payload_a)
    (tmp_path / "00001.ppm").write_bytes(payload_b)

    zip_map = {
        (len(payload_a), zlib.crc32(payload_a) & 0xFFFFFFFF): "00600.ppm",
        (len(payload_b), zlib.crc32(payload_b) & 0xFFFFFFFF): "00601.ppm",
    }
    boxes = fetch_test_gt.index_gt_lines(
        ["00600.ppm;10;20;30;40;1", "", "00601.ppm;5;6;15;16;14"]
    )
    matched, total, out_lines = fetch_test_gt.match_test_images(tmp_path, zip_map, boxes)
    assert matched == 2
    assert total == 2
    assert out_lines == ["00000.ppm;10;20;30;40;1", "00001.ppm;5;6;15;16;14"]


def test_fetch_test_gt_missing_dir(tmp_path: Path):
    with pytest.raises(FileNotFoundError):
        fetch_test_gt.match_test_images(tmp_path / "does_not_exist", {}, {})
