"""Match official GTSDB TestIJCNN2013 images against FullIJCNN2013.zip via CRC32."""

from __future__ import annotations

import argparse
import zlib
from collections import defaultdict
from pathlib import Path

DEFAULT_URL = "https://sid.erda.dk/public/archives/ff17dc924eba88d5d01a807357d6614c/FullIJCNN2013.zip"
DEFAULT_TEST_DIR = Path("data") / "GTSDB" / "TestIJCNN2013" / "TestIJCNN2013Download"
DEFAULT_OUT_GT = Path("data") / "GTSDB" / "test_gt.txt"


def index_gt_lines(gt_lines: list[str]) -> dict[str, list[str]]:
    """Group non-empty gt.txt annotation rows by image filename."""
    boxes_by_full_name: dict[str, list[str]] = defaultdict(list)
    for line in gt_lines:
        stripped = line.strip()
        if stripped:
            boxes_by_full_name[stripped.split(";", 1)[0]].append(stripped)
    return dict(boxes_by_full_name)


def match_test_images(
    test_dir: Path,
    zip_map: dict[tuple[int, int], str],
    boxes_by_name: dict[str, list[str]],
) -> tuple[int, int, list[str]]:
    """Match local .ppm test files by (file_size, CRC32) to archive filenames and remap gt.txt rows."""
    if not test_dir.is_dir():
        raise FileNotFoundError(f"Test image directory not found: {test_dir}")

    test_files = sorted(test_dir.glob("*.ppm"))
    if not test_files:
        raise FileNotFoundError(f"No .ppm files found in {test_dir}")

    matched = 0
    out_lines: list[str] = []
    for p in test_files:
        data = p.read_bytes()
        crc = zlib.crc32(data) & 0xFFFFFFFF
        full_name = zip_map.get((len(data), crc))
        if full_name:
            matched += 1
            for line in boxes_by_name.get(full_name, []):
                parts = line.split(";")
                parts[0] = p.name
                out_lines.append(";".join(parts))

    return matched, len(test_files), out_lines


def fetch_remote_index(url: str, min_ppm_bytes: int = 1_000_000) -> tuple[dict[tuple[int, int], str], list[str]]:
    """Read archive metadata and gt.txt from remote FullIJCNN2013.zip without downloading full images."""
    from remotezip import RemoteZip

    with RemoteZip(url) as z:
        infos = z.infolist()
        gt_entries = [i.filename for i in infos if i.filename.lower().endswith("gt.txt")]
        if not gt_entries:
            raise RuntimeError(f"No gt.txt entry found in archive at {url}")
        gt_lines = z.read(gt_entries[0]).decode("utf-8").splitlines()

        zip_map: dict[tuple[int, int], str] = {}
        for i in infos:
            if i.filename.lower().endswith(".ppm") and i.file_size > min_ppm_bytes:
                zip_map[(i.file_size, i.CRC)] = Path(i.filename).name

    return zip_map, gt_lines


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--test-dir", type=Path, default=DEFAULT_TEST_DIR, help="Directory with test .ppm images")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT_GT, help="Output path for remapped test_gt.txt")
    parser.add_argument("--url", default=DEFAULT_URL, help="Official FullIJCNN2013.zip URL")
    parser.add_argument(
        "--min-ppm-bytes",
        type=int,
        default=1_000_000,
        help="Minimum .ppm size in bytes to exclude small cropped sign patches",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    print("Reading index & gt.txt from official FullIJCNN2013.zip...")
    zip_map, gt_lines = fetch_remote_index(args.url, min_ppm_bytes=args.min_ppm_bytes)
    boxes_by_name = index_gt_lines(gt_lines)
    matched, total, out_lines = match_test_images(args.test_dir, zip_map, boxes_by_name)
    if matched == 0:
        raise RuntimeError(f"Matched 0/{total} test images in {args.test_dir}; refusing to write empty {args.out}")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("\n".join(out_lines) + "\n", encoding="utf-8")
    print(f"Matched {matched}/{total} test images.")
    print(f"Wrote {len(out_lines)} test boxes to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
