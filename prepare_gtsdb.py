"""Convert the official GTSDB download into the YOLO format (images + .txt labels + dataset .yaml).

Expected layout (what you downloaded):
    <src>/TrainIJCNN2013/00000.ppm ... 00599.ppm   (+ gt.txt, ReadMe.txt, sub-folders 00..42 = sign crops, ignored)
    <src>/TestIJCNN2013/...                         (300 test images; the official files may be numbered 00000-00299)
    --test-gt <file>                                (the official answers for the 300 TEST images, if you have them)

Run from your project folder (venv active):
    python prepare_gtsdb.py --src data/GTSDB --out datasets/gtsdb43 [--test-gt path/to/test_gt.txt]

Training answers are taken ONLY from the TrainIJCNN2013 folder. Test answers are taken ONLY from --test-gt.
Without --test-gt the test split is simply not created (train + validation still work).

Split = the paper's protocol: official 600 train / 300 test; 10 % of the 600 held out for validation.
Images are saved as high-quality JPG (quality 95) to keep the folder small enough to upload later.
"""

from __future__ import annotations

import argparse
import random
import shutil
from collections import Counter, defaultdict
from pathlib import Path

from gtsdb_classes import GTSDB_NAMES, NUM_CLASSES

# Backwards-compatible alias for callers importing `prepare_gtsdb.NAMES`
NAMES: list[str] = list(GTSDB_NAMES)


def find_image_folder(root: Path, expected_size: tuple[int, int] = (1360, 800)) -> Path | None:
    """Folder under `root` holding the full 1360x800 road images (copes with extra nested folders).
    Sub-folders with small sign crops are skipped because their images are not 1360x800."""
    from PIL import Image

    best: Path | None = None
    best_n = 0
    for d in [root] + [p for p in root.rglob("*") if p.is_dir()]:
        files = sorted(d.glob("*.ppm"))
        if len(files) < 50:
            continue
        with Image.open(files[0]) as im:
            if im.size != expected_size:
                continue
        if len(files) > best_n:
            best, best_n = d, len(files)
    return best


def parse_gt_line(line: str, num_classes: int = NUM_CLASSES) -> tuple[str, tuple[int, int, int, int, int]]:
    """Parse and validate a single semicolon-delimited GTSDB gt.txt row."""
    parts = [part.strip() for part in line.split(";")]
    if len(parts) != 6 or not parts[0]:
        raise ValueError(f"Expected 6 semicolon-separated fields in gt.txt line, got: {line!r}")
    fname = parts[0]
    try:
        x1, y1, x2, y2, cls_id = (int(parts[i]) for i in range(1, 6))
    except ValueError as exc:
        raise ValueError(f"Non-integer box coordinate or class ID in gt.txt line: {line!r}") from exc
    if not (0 <= cls_id < num_classes):
        raise ValueError(f"Class ID {cls_id} out of valid range [0, {num_classes - 1}] in line: {line!r}")
    return fname, (x1, y1, x2, y2, cls_id)


def box_to_yolo(
    x1: int, y1: int, x2: int, y2: int, width: int, height: int
) -> tuple[float, float, float, float] | None:
    """Clip pixel box to image bounds and convert to normalized YOLO (cx, cy, w, h)."""
    if width <= 0 or height <= 0:
        return None
    cx1, cy1 = max(0, x1), max(0, y1)
    cx2, cy2 = min(width, x2), min(height, y2)
    bw, bh = cx2 - cx1, cy2 - cy1
    if bw < 1 or bh < 1:
        return None
    return (cx1 + cx2) / 2.0 / width, (cy1 + cy2) / 2.0 / height, bw / width, bh / height


def read_gt(paths: list[Path], num_classes: int = NUM_CLASSES) -> dict[str, list[tuple[int, int, int, int, int]]]:
    """Merge every gt.txt we can find: {image_name: [(x1, y1, x2, y2, class_id), ...]}"""
    boxes: dict[str, set[tuple[int, int, int, int, int]]] = defaultdict(set)
    for p in paths:
        if not p.exists():
            continue
        for lineno, line in enumerate(p.read_text(encoding="utf-8").splitlines(), start=1):
            stripped = line.strip()
            if not stripped:
                continue
            try:
                fname, box = parse_gt_line(stripped, num_classes=num_classes)
            except ValueError as exc:
                raise ValueError(f"{p}:{lineno}: {exc}") from exc
            boxes[fname].add(box)
    return {f: sorted(v) for f, v in boxes.items()}


def split_train_val(
    train_imgs: list[Path],
    gt_train: dict[str, list[tuple[int, int, int, int, int]]],
    val_frac: float,
    seed: int,
    stratify: bool = False,
) -> tuple[list[Path], list[Path]]:
    """Split training images into (train_split, val_split).

    When stratify=False (default), preserves the exact paper random shuffle for `--seed`.
    When stratify=True, assigns images greedily by rarest class so classes with >=2 images
    appear in the training split instead of being swept entirely into validation.
    """
    if not (0.0 <= val_frac < 1.0):
        raise ValueError(f"val_frac must be in [0.0, 1.0), got {val_frac}")

    rng = random.Random(seed)
    n_val = round(len(train_imgs) * val_frac)
    if not stratify or n_val == 0:
        shuffled = train_imgs[:]
        rng.shuffle(shuffled)
        return shuffled[n_val:], shuffled[:n_val]

    img_classes = {p: {b[4] for b in gt_train.get(p.name, [])} for p in train_imgs}
    class_freq = Counter(c for classes in img_classes.values() for c in classes)
    total_per_class = Counter(class_freq)
    val_per_class: Counter[int] = Counter()

    # Keep shuffled tie-breaking deterministic
    candidates = train_imgs[:]
    rng.shuffle(candidates)
    # Process images containing rarer classes first so rare-class retention is prioritized
    candidates.sort(key=lambda p: (min((class_freq[c] for c in img_classes[p]), default=10**9), p.name))

    val_imgs: list[Path] = []
    train_split: list[Path] = []
    for p in candidates:
        classes = img_classes[p]
        if len(val_imgs) >= n_val:
            train_split.append(p)
            continue
        # Only move image to val if every class it contains still keeps >=1 image in train
        can_take = all(total_per_class[c] - val_per_class[c] > 1 for c in classes)
        if can_take:
            val_imgs.append(p)
            for c in classes:
                val_per_class[c] += 1
        else:
            train_split.append(p)

    # Top up val if rare-class protection left it short
    if len(val_imgs) < n_val:
        needed = n_val - len(val_imgs)
        val_imgs.extend(train_split[:needed])
        train_split = train_split[needed:]

    return sorted(train_split), sorted(val_imgs)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--src", required=True, help="folder containing TrainIJCNN2013, TestIJCNN2013 and gt.txt")
    ap.add_argument("--out", required=True)
    ap.add_argument("--test-gt", default=None, help="official answers for the 300 TEST images")
    ap.add_argument("--val-frac", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument(
        "--stratify",
        action="store_true",
        help="preserve rare classes in train split when selecting validation images",
    )
    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    from PIL import Image, ImageDraw

    a = parse_args(argv)
    if not (0.0 <= a.val_frac < 1.0):
        raise SystemExit(f"--val-frac must be in [0.0, 1.0), got {a.val_frac}")

    src, out = Path(a.src), Path(a.out)
    found: dict[str, Path] = {}
    for key in ("TrainIJCNN2013", "TestIJCNN2013"):
        if not (src / key).is_dir():
            raise SystemExit(f"Folder not found: {src / key}\nCheck the --src path.")
        folder = find_image_folder(src / key)
        if folder is None:
            raise SystemExit(f"No 1360x800 .ppm road images found anywhere inside {src / key}")
        found[key] = folder
    train_dir, test_dir = found["TrainIJCNN2013"], found["TestIJCNN2013"]
    print("train images folder:", train_dir)
    print("test images folder: ", test_dir)

    # Training answers: ONLY from the Train folder. (Test images can share file names such as 00000.ppm with
    # training images, so mixing answer files by file name would attach the wrong answers.)
    train_gt_files = sorted((src / "TrainIJCNN2013").rglob("gt.txt"))
    print("training answer file(s):", [str(g.relative_to(src)) for g in train_gt_files])
    gt_train = read_gt(train_gt_files)
    train_imgs = sorted(train_dir.glob("*.ppm"))
    test_imgs = sorted(test_dir.glob("*.ppm"))
    print(f"train images: {len(train_imgs)} (expected 600) | test images: {len(test_imgs)} (expected 300)")
    print(f"training boxes: {sum(len(gt_train.get(p.name, [])) for p in train_imgs)}")

    gt_test: dict[str, list[tuple[int, int, int, int, int]]] = {}
    if a.test_gt:
        gt_test = read_gt([Path(a.test_gt)])
        train_set = {b for v in gt_train.values() for b in v}
        test_set = {b for v in gt_test.values() for b in v}
        if test_set and len(test_set & train_set) / len(test_set) > 0.5:
            raise SystemExit(
                "--test-gt looks like the TRAINING answers (most lines are identical to them). "
                "That is not the test answer file."
            )
        print(f"test answers: {sum(len(v) for v in gt_test.values())} boxes in {len(gt_test)} images")
    else:
        print("NOTE: no --test-gt given -> the test split will NOT be created (train + validation only).")

    train_split, val_split = split_train_val(
        train_imgs, gt_train, val_frac=a.val_frac, seed=a.seed, stratify=a.stratify
    )
    jobs = [(p, "val") for p in val_split] + [(p, "train") for p in train_split]
    if gt_test:
        jobs += [(p, "test") for p in test_imgs]
    gt_of = {"train": gt_train, "val": gt_train, "test": gt_test}
    splits = ["train", "val"] + (["test"] if gt_test else [])

    for sub in ("images", "labels", "preview"):  # remove leftovers from earlier runs
        shutil.rmtree(out / sub, ignore_errors=True)
    for sp in splits:
        (out / "images" / sp).mkdir(parents=True, exist_ok=True)
        (out / "labels" / sp).mkdir(parents=True, exist_ok=True)
    (out / "preview").mkdir(parents=True, exist_ok=True)

    counts = {sp: Counter() for sp in splits}
    previews = {"train": 0, "test": 0}
    for p, split in jobs:
        with Image.open(p) as raw_im:
            im = raw_im.convert("RGB")
        w, h = im.size
        lines: list[str] = []
        kept: list[tuple[int, int, int, int, int]] = []
        for x1, y1, x2, y2, c in gt_of[split].get(p.name, []):
            yolo_box = box_to_yolo(x1, y1, x2, y2, w, h)
            if yolo_box is None:
                continue
            cx, cy, bw, bh = yolo_box
            lines.append(f"{c} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")
            kept.append((max(0, x1), max(0, y1), min(w, x2), min(h, y2), c))
            counts[split][c] += 1
        # test and train images can share names (00000.jpg), but they are saved in different folders
        im.save(out / "images" / split / (p.stem + ".jpg"), quality=95)
        (out / "labels" / split / (p.stem + ".txt")).write_text("\n".join(lines), encoding="utf-8")

        pk = split if split in previews else None
        if pk and kept and previews[pk] < (8 if pk == "train" else 6):  # draw the answers so YOU can check them
            d = ImageDraw.Draw(im)
            for x1, y1, x2, y2, c in kept:
                d.rectangle([x1, y1, x2, y2], outline=(255, 0, 0), width=3)
                d.text((x1, max(0, y1 - 12)), f"{c}:{NAMES[c]}", fill=(255, 255, 0))
            im.save(out / "preview" / f"check_{pk}_{p.stem}.jpg", quality=90)
            previews[pk] += 1

    names = "\n".join(f"  {i}: {n}" for i, n in enumerate(NAMES))
    test_line = "test: images/test\n" if gt_test else ""
    (out / "gtsdb43.yaml").write_text(
        f"path: {out.resolve().as_posix()}\ntrain: images/train\nval: images/val\n{test_line}names:\n{names}\n",
        encoding="utf-8",
    )

    print("\nboxes per split:", {sp: sum(c.values()) for sp, c in counts.items()})
    zero = [f"{c}:{NAMES[c]}" for c in range(NUM_CLASSES) if counts["train"][c] == 0]
    few = [f"{c}:{NAMES[c]}({counts['train'][c]})" for c in range(NUM_CLASSES) if 0 < counts["train"][c] < 5]
    print("classes with ZERO training boxes:", zero or "none")
    print("classes with fewer than 5 training boxes:", few or "none")
    print(f"\nDone. Dataset file: {out / 'gtsdb43.yaml'}")
    print(f"Open the pictures in {out / 'preview'} and check that the boxes sit on the signs.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
