"""Convert the official GTSDB download into the YOLO format (images + .txt labels + dataset .yaml).

Expected layout (what you downloaded):
    <src>/TrainIJCNN2013/00000.ppm ... 00599.ppm   (+ gt.txt, ReadMe.txt, sub-folders 00..42 = sign crops, ignored)
    <src>/TestIJCNN2013/...                         (300 test images; the official files may be numbered 00000-00299)
    --test-gt <file>                                (the official answers for the 300 TEST images, if you have them)

Run from your project folder (venv active):
    python prepare_gtsdb.py --src data\\GTSDB --out datasets\\gtsdb43 [--test-gt path\\to\\test_gt.txt]

Training answers are taken ONLY from the TrainIJCNN2013 folder. Test answers are taken ONLY from --test-gt.
Without --test-gt the test split is simply not created (train + validation still work).

Split = the paper's protocol: official 600 train / 300 test; 10 % of the 600 held out for validation.
Images are saved as high-quality JPG (quality 95) to keep the folder small enough to upload later.
"""
import argparse
import random
import shutil
from collections import Counter, defaultdict
from pathlib import Path

from PIL import Image, ImageDraw

# Class names, in the order of the official ReadMe.txt (IDs 0-42)
NAMES = [
    "speed_limit_20", "speed_limit_30", "speed_limit_50", "speed_limit_60", "speed_limit_70",
    "speed_limit_80", "end_speed_limit_80", "speed_limit_100", "speed_limit_120", "no_overtaking",
    "no_overtaking_trucks", "priority_next_intersection", "priority_road", "give_way", "stop",
    "no_traffic_both_ways", "no_trucks", "no_entry", "danger", "bend_left", "bend_right", "bend",
    "uneven_road", "slippery_road", "road_narrows", "construction", "traffic_signal",
    "pedestrian_crossing", "school_crossing", "cycles_crossing", "snow", "animals", "end_restrictions",
    "go_right", "go_left", "go_straight", "go_right_or_straight", "go_left_or_straight", "keep_right",
    "keep_left", "roundabout", "end_no_overtaking", "end_no_overtaking_trucks",
]
assert len(NAMES) == 43


def find_image_folder(root):
    """Folder under `root` holding the full 1360x800 road images (copes with extra nested folders).
    Sub-folders with small sign crops are skipped because their images are not 1360x800."""
    best, best_n = None, 0
    for d in [root] + [p for p in root.rglob("*") if p.is_dir()]:
        files = sorted(d.glob("*.ppm"))
        if len(files) < 50:
            continue
        with Image.open(files[0]) as im:
            if im.size != (1360, 800):
                continue
        if len(files) > best_n:
            best, best_n = d, len(files)
    return best


def read_gt(paths):
    """Merge every gt.txt we can find: {image_name: [(x1, y1, x2, y2, class_id), ...]}"""
    boxes = defaultdict(set)
    for p in paths:
        if not p.exists():
            continue
        for line in p.read_text().splitlines():
            line = line.strip()
            if not line:
                continue
            f, x1, y1, x2, y2, c = line.split(";")
            boxes[f].add((int(x1), int(y1), int(x2), int(y2), int(c)))
    return {f: sorted(v) for f, v in boxes.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True, help="folder containing TrainIJCNN2013, TestIJCNN2013 and gt.txt")
    ap.add_argument("--out", required=True)
    ap.add_argument("--test-gt", default=None, help="official answers for the 300 TEST images")
    ap.add_argument("--val-frac", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    src, out = Path(a.src), Path(a.out)
    found = {}
    for key in ("TrainIJCNN2013", "TestIJCNN2013"):
        if not (src / key).is_dir():
            raise SystemExit(f"Folder not found: {src / key}\nCheck the --src path.")
        found[key] = find_image_folder(src / key)
        if found[key] is None:
            raise SystemExit(f"No 1360x800 .ppm road images found anywhere inside {src / key}")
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

    gt_test = {}
    if a.test_gt:
        gt_test = read_gt([Path(a.test_gt)])
        train_set = {b for v in gt_train.values() for b in v}
        test_set = {b for v in gt_test.values() for b in v}
        if test_set and len(test_set & train_set) / len(test_set) > 0.5:
            raise SystemExit("--test-gt looks like the TRAINING answers (most lines are identical to them). "
                             "That is not the test answer file.")
        print(f"test answers: {sum(len(v) for v in gt_test.values())} boxes in {len(gt_test)} images")
    else:
        print("NOTE: no --test-gt given -> the test split will NOT be created (train + validation only).")

    rng = random.Random(a.seed)
    shuffled = train_imgs[:]
    rng.shuffle(shuffled)
    n_val = round(len(shuffled) * a.val_frac)
    jobs = [(p, "val") for p in shuffled[:n_val]] + [(p, "train") for p in shuffled[n_val:]]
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
        im = Image.open(p).convert("RGB")
        w, h = im.size
        lines, kept = [], []
        for x1, y1, x2, y2, c in gt_of[split].get(p.name, []):
            x1, y1, x2, y2 = max(0, x1), max(0, y1), min(w, x2), min(h, y2)
            if x2 - x1 < 1 or y2 - y1 < 1:
                continue
            lines.append(f"{c} {(x1+x2)/2/w:.6f} {(y1+y2)/2/h:.6f} {(x2-x1)/w:.6f} {(y2-y1)/h:.6f}")
            kept.append((x1, y1, x2, y2, c))
            counts[split][c] += 1
        # test and train images can share names (00000.jpg), but they are saved in different folders
        im.save(out / "images" / split / (p.stem + ".jpg"), quality=95)
        (out / "labels" / split / (p.stem + ".txt")).write_text("\n".join(lines))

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
        f"path: {out.resolve().as_posix()}\ntrain: images/train\nval: images/val\n{test_line}names:\n{names}\n")

    print("\nboxes per split:", {sp: sum(c.values()) for sp, c in counts.items()})
    zero = [f"{c}:{NAMES[c]}" for c in range(43) if counts["train"][c] == 0]
    few = [f"{c}:{NAMES[c]}({counts['train'][c]})" for c in range(43) if 0 < counts["train"][c] < 5]
    print("classes with ZERO training boxes:", zero or "none")
    print("classes with fewer than 5 training boxes:", few or "none")
    print(f"\nDone. Dataset file: {out / 'gtsdb43.yaml'}")
    print(f"Open the pictures in {out / 'preview'} and check that the boxes sit on the signs.")


if __name__ == "__main__":
    main()
