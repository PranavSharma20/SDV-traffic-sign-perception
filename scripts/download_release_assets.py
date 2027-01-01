"""Download model weights and demo media from GitHub Releases using stdlib only."""

from __future__ import annotations

import argparse
import json
import os
import urllib.request
from pathlib import Path
from typing import Any

DEFAULT_REPO = "PranavSharma20/SDV-traffic-sign-perception"
DEFAULT_TAG = "v1.0.0"


def validate_asset_name(name: str) -> str:
    """Reject path traversal or absolute paths in release asset filenames."""
    if not name or name in (".", ".."):
        raise ValueError(f"Invalid asset name: {name!r}")
    if "/" in name or "\\" in name or Path(name).is_absolute():
        raise ValueError(f"Unsafe asset filename (must be a bare basename): {name!r}")
    return name


def fetch_release_metadata(repo: str, tag: str) -> dict[str, Any]:
    """Fetch GitHub release metadata JSON for `<repo>` and `<tag>`."""
    url = f"https://api.github.com/repos/{repo}/releases/tags/{tag}"
    headers = {"Accept": "application/vnd.github+json", "User-Agent": "sdv-sign-perception-downloader"}
    token = os.environ.get("GITHUB_TOKEN")
    if token:
        headers["Authorization"] = f"Bearer {token}"
    req = urllib.request.Request(url, headers=headers)
    with urllib.request.urlopen(req, timeout=30) as resp:
        return json.loads(resp.read().decode("utf-8"))


def select_assets(assets: list[dict[str, Any]], requested: list[str] | None) -> list[dict[str, Any]]:
    """Filter release assets by explicit names (or return all if none specified)."""
    if not requested:
        return assets
    wanted = {validate_asset_name(n) for n in requested}
    selected = [a for a in assets if a.get("name") in wanted]
    found = {a.get("name") for a in selected}
    missing = sorted(wanted - found)
    if missing:
        raise ValueError(f"Requested asset(s) not found in release: {', '.join(missing)}")
    return selected


def download_file(url: str, dest: Path, chunk_size: int = 1024 * 1024) -> int:
    """Stream-download `url` to `dest` and return total bytes written."""
    headers = {"User-Agent": "sdv-sign-perception-downloader"}
    token = os.environ.get("GITHUB_TOKEN")
    if token:
        headers["Authorization"] = f"Bearer {token}"
    req = urllib.request.Request(url, headers=headers)
    dest.parent.mkdir(parents=True, exist_ok=True)
    total = 0
    with urllib.request.urlopen(req, timeout=60) as resp, dest.open("wb") as out:
        while True:
            chunk = resp.read(chunk_size)
            if not chunk:
                break
            out.write(chunk)
            total += len(chunk)
    return total


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", default=DEFAULT_REPO, help="GitHub owner/repo")
    parser.add_argument("--tag", default=DEFAULT_TAG, help="Release tag to fetch")
    parser.add_argument("--dest", type=Path, default=Path("."), help="Destination directory")
    parser.add_argument("--asset", action="append", default=None, help="Specific asset name (repeatable)")
    parser.add_argument("--list", action="store_true", help="List available release assets without downloading")
    parser.add_argument("--dry-run", action="store_true", help="Print what would be downloaded without writing files")
    parser.add_argument("--force", action="store_true", help="Overwrite existing files")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    release = fetch_release_metadata(args.repo, args.tag)
    assets = select_assets(release.get("assets", []), args.asset)

    if args.list:
        for asset in assets:
            size_mb = float(asset.get("size", 0)) / (1024.0 * 1024.0)
            print(f"{asset['name']}\t{size_mb:.2f} MiB")
        return 0

    for asset in assets:
        name = validate_asset_name(asset["name"])
        target = args.dest / name
        size_mb = float(asset.get("size", 0)) / (1024.0 * 1024.0)
        if target.exists() and not args.force:
            print(f"[SKIP] {target} already exists (use --force to overwrite)")
            continue
        if args.dry_run:
            print(f"[DRY-RUN] Would download {name} ({size_mb:.2f} MiB) -> {target}")
            continue
        print(f"[DOWNLOAD] {name} ({size_mb:.2f} MiB) -> {target} ...")
        written = download_file(asset["browser_download_url"], target)
        print(f"[OK] Saved {target} ({written / (1024.0 * 1024.0):.2f} MiB)")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
