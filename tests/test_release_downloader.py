"""Tests for stdlib GitHub Release asset downloader."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "scripts"))

import download_release_assets as downloader  # noqa: E402


def test_validate_asset_name_rejects_traversal():
    assert downloader.validate_asset_name("best_baseline_y11s_1280.pt") == "best_baseline_y11s_1280.pt"
    for bad in ("", ".", "..", "../evil.pt", "sub/file.pt", r"sub\file.pt", "/etc/passwd"):
        with pytest.raises(ValueError):
            downloader.validate_asset_name(bad)


def test_select_assets_filters_and_reports_missing():
    assets = [
        {"name": "a.pt", "size": 100, "browser_download_url": "https://example.invalid/a.pt"},
        {"name": "b.mp4", "size": 200, "browser_download_url": "https://example.invalid/b.mp4"},
    ]
    assert len(downloader.select_assets(assets, None)) == 2
    assert [a["name"] for a in downloader.select_assets(assets, ["b.mp4"])] == ["b.mp4"]
    with pytest.raises(ValueError, match="missing.pt"):
        downloader.select_assets(assets, ["missing.pt"])


def test_cli_list_and_dry_run(monkeypatch, capsys, tmp_path: Path):
    fake_release = {
        "assets": [
            {
                "name": "best_baseline_y11s_1280.pt",
                "size": 1024 * 1024 * 2,
                "browser_download_url": "https://example.invalid/best.pt",
            }
        ]
    }
    monkeypatch.setattr(downloader, "fetch_release_metadata", lambda repo, tag: fake_release)

    assert downloader.main(["--list"]) == 0
    out_list = capsys.readouterr().out
    assert "best_baseline_y11s_1280.pt" in out_list
    assert "2.00 MiB" in out_list

    assert downloader.main(["--dest", str(tmp_path), "--dry-run"]) == 0
    out_dry = capsys.readouterr().out
    assert "[DRY-RUN]" in out_dry
    assert not (tmp_path / "best_baseline_y11s_1280.pt").exists()


def test_readme_has_no_machine_specific_paths():
    readme = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
    assert r"C:\Users\2005p" not in readme
    assert "/mnt/c/Users/2005p" not in readme
    assert "1479.07" in readme
    assert json.loads((REPO_ROOT / "outputs" / "cpu_benchmark_y11s_1280.json").read_text(encoding="utf-8"))[
        "openvino_cpu"
    ]["avg_ms"] == 1479.07
