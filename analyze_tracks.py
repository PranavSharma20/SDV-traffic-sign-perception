"""Offline diagnostics CLI for ByteTrack traffic sign JSON logs."""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from tracking_smoother import RawDetection, TemporalSignTracker


def _count_class_flips(sequence: list[str | int]) -> int:
    return sum(1 for prev, curr in zip(sequence, sequence[1:]) if prev != curr)


def analyze_tracks_payload(
    payload: dict[str, Any],
    ood_threshold: float = 0.45,
    min_confidence: float = 0.40,
) -> dict[str, Any]:
    """Compute lifespan, class-flip, low-confidence OOD, and smoother stability stats."""
    frames = payload["frames"]
    fps = float(payload.get("fps", 24.0)) or 24.0

    per_track_frames: dict[int, list[int]] = defaultdict(list)
    per_track_classes: dict[int, list[str]] = defaultdict(list)
    per_track_confs: dict[int, list[float]] = defaultdict(list)
    total_dets = 0
    confirmed_dets = 0

    uniform_tracker = TemporalSignTracker(weighting="uniform", switch_hysteresis=0.0)
    hyst_tracker = TemporalSignTracker(weighting="confidence", switch_hysteresis=0.15, ood_conf_threshold=ood_threshold)
    uniform_seq: dict[int, list[int]] = defaultdict(list)
    hyst_seq: dict[int, list[int]] = defaultdict(list)

    for rec in frames:
        f_idx = int(rec["frame"])
        raw_batch: list[RawDetection] = []
        for d in rec.get("detections", []):
            total_dets += 1
            if d.get("confirmed", False):
                confirmed_dets += 1
            tid = int(d["track_id"])
            cls_name = str(d["class_name"])
            conf = float(d["confidence"])
            per_track_frames[tid].append(f_idx)
            per_track_classes[tid].append(cls_name)
            per_track_confs[tid].append(conf)
            raw_batch.append(
                RawDetection(
                    track_id=tid,
                    class_id=int(d["class_id"]),
                    confidence=conf,
                    bbox_xyxy=tuple(int(v) for v in d["bbox_xyxy"]),
                )
            )

        for sm in uniform_tracker.update(f_idx, raw_batch):
            if sm.confirmed:
                uniform_seq[sm.track_id].append(sm.class_id)
        for sm in hyst_tracker.update(f_idx, raw_batch):
            if sm.confirmed:
                hyst_seq[sm.track_id].append(sm.class_id)

    track_stats: list[dict[str, Any]] = []
    class_flip_tracks: list[dict[str, Any]] = []
    ood_candidates: list[dict[str, Any]] = []

    for tid in sorted(per_track_frames):
        f_list = per_track_frames[tid]
        c_list = per_track_classes[tid]
        confs = per_track_confs[tid]
        unique_classes = list(dict.fromkeys(c_list))
        flips = _count_class_flips(c_list)
        mean_conf = sum(confs) / len(confs)
        entry = {
            "track_id": tid,
            "hits": len(f_list),
            "first_frame": f_list[0],
            "last_frame": f_list[-1],
            "duration_s": round((f_list[-1] - f_list[0] + 1) / fps, 3),
            "mean_conf": round(mean_conf, 3),
            "min_conf": round(min(confs), 3),
            "max_conf": round(max(confs), 3),
            "unique_classes": unique_classes,
            "class_counts": dict(Counter(c_list)),
            "class_flips": flips,
        }
        track_stats.append(entry)
        if flips > 0:
            class_flip_tracks.append(
                {
                    "track_id": tid,
                    "class_flips": flips,
                    "unique_classes": unique_classes,
                    "class_counts": entry["class_counts"],
                }
            )
        if mean_conf < ood_threshold and len(f_list) >= 2:
            ood_candidates.append(
                {
                    "track_id": tid,
                    "mean_conf": entry["mean_conf"],
                    "dominant_class": Counter(c_list).most_common(1)[0][0],
                    "hits": len(f_list),
                }
            )

    uniform_flips = sum(_count_class_flips(seq) for seq in uniform_seq.values())
    hyst_flips = sum(_count_class_flips(seq) for seq in hyst_seq.values())

    return {
        "video": payload.get("video"),
        "model": payload.get("model"),
        "total_frames": len(frames),
        "fps": fps,
        "total_detections": total_dets,
        "confirmed_detections": confirmed_dets,
        "tentative_rejected": total_dets - confirmed_dets,
        "unique_track_ids": len(per_track_frames),
        "min_confidence_ref": min_confidence,
        "ood_threshold": ood_threshold,
        "class_flip_tracks": class_flip_tracks,
        "ood_candidates": ood_candidates,
        "smoother_comparison": {
            "uniform_majority_flips": uniform_flips,
            "confidence_hysteresis_flips": hyst_flips,
            "flips_reduced": uniform_flips - hyst_flips,
        },
        "tracks": track_stats,
    }


def format_report(report: dict[str, Any]) -> str:
    lines = [
        f"Track Diagnostics: {report.get('video')} ({report['total_frames']} frames @ {report['fps']:.1f} FPS)",
        f"Detections: {report['total_detections']} total | {report['confirmed_detections']} confirmed | "
        f"{report['tentative_rejected']} tentative | {report['unique_track_ids']} unique track IDs",
        "",
        f"Class-Flip Tracks ({len(report['class_flip_tracks'])}):",
    ]
    if report["class_flip_tracks"]:
        for item in report["class_flip_tracks"]:
            lines.append(
                f"  - ID:{item['track_id']} ({item['class_flips']} flips): {item['class_counts']}"
            )
    else:
        lines.append("  - none")

    lines.append(f"\nLow-Confidence OOD Candidates (< {report['ood_threshold']:.2f}, hits >= 2):")
    if report["ood_candidates"]:
        for item in report["ood_candidates"]:
            lines.append(
                f"  - ID:{item['track_id']} {item['dominant_class']} "
                f"(mean_conf={item['mean_conf']:.3f}, hits={item['hits']})"
            )
    else:
        lines.append("  - none")

    cmp = report["smoother_comparison"]
    lines.append(
        f"\nSmoother Stability (replay over logged classes): "
        f"uniform_flips={cmp['uniform_majority_flips']} -> "
        f"confidence_hysteresis_flips={cmp['confidence_hysteresis_flips']} "
        f"(delta={cmp['flips_reduced']:+d})"
    )
    return "\n".join(lines)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tracks", type=Path, default=Path("outputs/clip_tracks_1280.json"))
    parser.add_argument("--ood-threshold", type=float, default=0.45)
    parser.add_argument("--min-confidence", type=float, default=0.40)
    parser.add_argument("--out-json", type=Path, default=None)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if not args.tracks.is_file():
        raise SystemExit(f"Tracks file not found: {args.tracks}")
    payload = json.loads(args.tracks.read_text(encoding="utf-8"))
    report = analyze_tracks_payload(
        payload,
        ood_threshold=args.ood_threshold,
        min_confidence=args.min_confidence,
    )
    print(format_report(report))
    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
