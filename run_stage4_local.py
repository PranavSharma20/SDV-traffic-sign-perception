"""Stage 4 edge runtime export, percentile CPU benchmark, and ByteTrack video pipeline."""

from __future__ import annotations

import argparse
import collections
import json
import math
import os
import platform
import statistics
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from tracking_smoother import RawDetection, TemporalSignTracker


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", default="best_baseline_y11s_1280.pt", help="PyTorch .pt checkpoint path")
    parser.add_argument("--video", default="clip.mp4", help="Input dashcam video path")
    parser.add_argument("--out-dir", type=Path, default=Path("outputs"), help="Directory for output artifacts")
    parser.add_argument("--imgsz", nargs=2, type=int, default=[768, 1280], metavar=("H", "W"))
    parser.add_argument("--device", default="cpu", help="Inference device (cpu, 0, etc.)")
    parser.add_argument("--conf", type=float, default=0.25, help="Detection confidence threshold")
    parser.add_argument("--iou", type=float, default=0.50, help="NMS IoU threshold")
    parser.add_argument("--tracker", default="bytetrack.yaml", help="Ultralytics tracker config")
    parser.add_argument("--warmup", type=int, default=5, help="Warmup iterations before timing")
    parser.add_argument("--runs", type=int, default=20, help="Timed benchmark iterations")
    parser.add_argument("--window-size", type=int, default=7, help="Temporal smoothing window size")
    parser.add_argument("--min-hits", type=int, default=2, help="Hits required to confirm a track")
    parser.add_argument("--weighting", choices=("confidence", "uniform"), default="confidence")
    parser.add_argument("--hysteresis", type=float, default=0.15, help="Switch hysteresis margin [0, 1]")
    parser.add_argument("--ood-threshold", type=float, default=0.45, help="Low-confidence OOD flag threshold")
    parser.add_argument("--max-frames", type=int, default=0, help="Optional cap on tracked frames (0 = all)")
    parser.add_argument("--skip-export", action="store_true", help="Skip ONNX/OpenVINO export step")
    parser.add_argument("--skip-benchmark", action="store_true", help="Skip microbenchmark step")
    parser.add_argument("--skip-tracking", action="store_true", help="Skip video tracking step")
    return parser.parse_args(argv)


def _percentile(sorted_vals: list[float], pct: float) -> float:
    if not sorted_vals:
        raise ValueError("Cannot compute percentile of empty sequence")
    if len(sorted_vals) == 1:
        return sorted_vals[0]
    rank = (pct / 100.0) * (len(sorted_vals) - 1)
    lo = math.floor(rank)
    hi = math.ceil(rank)
    if lo == hi:
        return sorted_vals[lo]
    frac = rank - lo
    return sorted_vals[lo] + frac * (sorted_vals[hi] - sorted_vals[lo])


def summarize_timings(times_ms: Sequence[float]) -> dict[str, float]:
    """Return percentile latency summary preserving legacy `avg_ms` and `fps` keys."""
    if not times_ms:
        raise ValueError("times_ms must contain at least one timing sample")
    vals = sorted(float(t) for t in times_ms)
    mean_ms = statistics.fmean(vals)
    median_ms = statistics.median(vals)
    p95_ms = _percentile(vals, 95.0)
    std_ms = statistics.stdev(vals) if len(vals) > 1 else 0.0
    return {
        "avg_ms": round(mean_ms, 2),
        "fps": round(1000.0 / mean_ms, 2) if mean_ms > 0 else 0.0,
        "mean_ms": round(mean_ms, 2),
        "median_ms": round(median_ms, 2),
        "p95_ms": round(p95_ms, 2),
        "min_ms": round(vals[0], 2),
        "max_ms": round(vals[-1], 2),
        "std_ms": round(std_ms, 2),
        "fps_mean": round(1000.0 / mean_ms, 2) if mean_ms > 0 else 0.0,
        "fps_median": round(1000.0 / median_ms, 2) if median_ms > 0 else 0.0,
        "runs": len(vals),
    }


def bench_runtime(
    label: str,
    model_obj: Any,
    sample_frame: Any,
    imgsz: tuple[int, int],
    device: str = "cpu",
    warmup: int = 5,
    runs: int = 20,
) -> dict[str, float]:
    for _ in range(max(0, warmup)):
        model_obj.predict(sample_frame, imgsz=imgsz, device=device, verbose=False)
    times_ms: list[float] = []
    for _ in range(runs):
        t0 = time.perf_counter()
        model_obj.predict(sample_frame, imgsz=imgsz, device=device, verbose=False)
        times_ms.append((time.perf_counter() - t0) * 1000.0)
    summary = summarize_timings(times_ms)
    print(
        f"  {label:<18}: mean={summary['mean_ms']:7.1f} ms | med={summary['median_ms']:7.1f} ms | "
        f"p95={summary['p95_ms']:7.1f} ms ({summary['fps_median']:4.2f} FPS med)"
    )
    return summary


def _read_video_metadata(video_path: str):
    import cv2

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        cap.release()
        raise RuntimeError(f"Could not open video: {video_path}")
    try:
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        ok, sample_frame = cap.read()
        if not ok:
            raise RuntimeError(f"Could not read first frame from video: {video_path}")
    finally:
        cap.release()
    return fps, width, height, total_frames, sample_frame


def run_tracking(
    model_obj: Any,
    model_label: str,
    args: argparse.Namespace,
    fps: float,
    width: int,
    height: int,
    total_frames: int,
    out_video: Path,
    out_tracks: Path,
) -> dict[str, Any]:
    import cv2

    imgsz = (int(args.imgsz[0]), int(args.imgsz[1]))
    writer = cv2.VideoWriter(str(out_video), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
    if not writer.isOpened():
        writer.release()
        raise RuntimeError(f"Could not open VideoWriter for: {out_video}")

    smoother = TemporalSignTracker(
        window_size=args.window_size,
        min_hits=args.min_hits,
        weighting=args.weighting,
        switch_hysteresis=args.hysteresis,
        ood_conf_threshold=args.ood_threshold,
    )
    frames_log: list[dict[str, Any]] = []
    unique_signs: collections.Counter[str] = collections.Counter()
    t_start = time.perf_counter()

    try:
        results_gen = model_obj.track(
            source=args.video,
            tracker=args.tracker,
            imgsz=imgsz,
            conf=args.conf,
            iou=args.iou,
            device=args.device,
            persist=True,
            stream=True,
            verbose=False,
        )
        for frame_idx, r in enumerate(results_gen):
            if args.max_frames > 0 and frame_idx >= args.max_frames:
                break
            frame = r.orig_img.copy()
            raw_dets: list[RawDetection] = []
            if r.boxes is not None and len(r.boxes) > 0:
                boxes_xyxy = r.boxes.xyxy.cpu().numpy()
                confs = r.boxes.conf.cpu().numpy()
                clss = r.boxes.cls.cpu().numpy().astype(int)
                ids = r.boxes.id.cpu().numpy().astype(int) if r.boxes.id is not None else [-1] * len(clss)
                for (x1, y1, x2, y2), conf, raw_cls, tid in zip(boxes_xyxy, confs, clss, ids):
                    raw_dets.append(
                        RawDetection(
                            track_id=int(tid),
                            class_id=int(raw_cls),
                            confidence=float(conf),
                            bbox_xyxy=(int(x1), int(y1), int(x2), int(y2)),
                        )
                    )

            smoothed_dets = smoother.update(frame_idx, raw_dets)
            frame_dets: list[dict[str, Any]] = []
            for sm in smoothed_dets:
                name = model_obj.names[sm.class_id]
                if sm.confirmed:
                    unique_signs[f"ID{sm.track_id}:{name}"] += 1
                color = (0, 165, 255) if sm.ood_warning else ((0, 220, 0) if sm.confirmed else (0, 215, 255))
                ix1, iy1, ix2, iy2 = sm.bbox_xyxy
                cv2.rectangle(frame, (ix1, iy1), (ix2, iy2), color, 2)
                label = f"ID:{sm.track_id} {name} {sm.confidence:.2f}" if sm.track_id >= 0 else f"{name} {sm.confidence:.2f}"
                if sm.ood_warning:
                    label += " [LOW]"
                cv2.putText(frame, label, (ix1, max(20, iy1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2, cv2.LINE_AA)
                frame_dets.append(
                    {
                        "track_id": sm.track_id,
                        "class_id": sm.class_id,
                        "raw_class_id": sm.raw_class_id,
                        "class_name": name,
                        "confidence": round(sm.confidence, 3),
                        "confirmed": sm.confirmed,
                        "ood_warning": sm.ood_warning,
                        "bbox_xyxy": [ix1, iy1, ix2, iy2],
                    }
                )

            writer.write(frame)
            frames_log.append(
                {
                    "frame": frame_idx,
                    "timestamp_s": round(frame_idx / fps, 3),
                    "detections": frame_dets,
                }
            )
            if (frame_idx + 1) % 25 == 0 or (frame_idx + 1) == total_frames:
                elapsed = time.perf_counter() - t_start
                print(f"  Processed {frame_idx + 1}/{total_frames} frames ({elapsed:.1f}s elapsed)")
    finally:
        writer.release()

    elapsed_s = time.perf_counter() - t_start
    n_frames = len(frames_log)
    avg_ms = (elapsed_s * 1000.0 / n_frames) if n_frames > 0 else 0.0
    summary = {
        "model": model_label,
        "video": args.video,
        "resolution": [width, height],
        "fps": fps,
        "total_frames": n_frames,
        "confirmed_tracks": dict(unique_signs),
        "frames": frames_log,
    }
    out_tracks.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return {
        "total_frames": n_frames,
        "elapsed_s": round(elapsed_s, 3),
        "avg_ms_per_frame": round(avg_ms, 2),
        "fps": round(1000.0 / avg_ms, 2) if avg_ms > 0 else 0.0,
        "confirmed_tracks": len(unique_signs),
    }


def main(argv: list[str] | None = None) -> int:
    from ultralytics import YOLO

    try:
        import tversky_fusion_yolo  # noqa: F401  # needed when loading TverskyFusion checkpoints
    except ImportError:
        pass

    args = parse_args(argv)
    if args.runs <= 0:
        raise SystemExit(f"--runs must be > 0, got {args.runs}")
    if args.warmup < 0:
        raise SystemExit(f"--warmup must be >= 0, got {args.warmup}")
    if not os.path.isfile(args.weights):
        raise SystemExit(f"Weights file not found: {args.weights}")
    if not os.path.isfile(args.video):
        raise SystemExit(f"Video file not found: {args.video}")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    imgsz = (int(args.imgsz[0]), int(args.imgsz[1]))
    stem = Path(args.weights).stem
    onnx_path = Path(f"{stem}.onnx")
    ov_dir = Path(f"{stem}_openvino_model")
    out_video = args.out_dir / f"{Path(args.video).stem}_{stem}_tracked.mp4"
    out_tracks = args.out_dir / f"{Path(args.video).stem}_{stem}_tracks.json"
    out_bench = args.out_dir / f"cpu_benchmark_{stem}.json"

    fps, width, height, total_frames, sample_frame = _read_video_metadata(args.video)
    print(f"Video: {args.video} ({width}x{height} @ {fps:.1f} FPS, {total_frames} frames)")

    pt_model = YOLO(args.weights)
    if not args.skip_export:
        if not onnx_path.exists():
            print(f"\n[Export] Exporting ONNX ({imgsz[0]}x{imgsz[1]})...")
            pt_model.export(format="onnx", imgsz=imgsz, simplify=True)
        if not ov_dir.exists():
            print(f"\n[Export] Exporting OpenVINO ({imgsz[0]}x{imgsz[1]})...")
            pt_model.export(format="openvino", imgsz=imgsz)

    bench_results: dict[str, Any] = {
        "imgsz": list(imgsz),
        "weights": args.weights,
        "platform": {
            "python": platform.python_version(),
            "system": platform.system(),
            "processor": platform.processor(),
            "cpu_count": os.cpu_count(),
        },
    }

    ov_model = YOLO(str(ov_dir), task="detect") if ov_dir.exists() else None
    if not args.skip_benchmark:
        print(f"\n[Benchmark] Inference @ {imgsz[0]}x{imgsz[1]} (device={args.device}, warmup={args.warmup}, runs={args.runs}):")
        bench_results["pytorch_cpu"] = bench_runtime(
            "PyTorch", pt_model, sample_frame, imgsz, device=args.device, warmup=args.warmup, runs=args.runs
        )
        if onnx_path.exists():
            onnx_model = YOLO(str(onnx_path), task="detect")
            bench_results["onnx_cpu"] = bench_runtime(
                "ONNX Runtime", onnx_model, sample_frame, imgsz, device=args.device, warmup=args.warmup, runs=args.runs
            )
        if ov_model is not None:
            bench_results["openvino_cpu"] = bench_runtime(
                "OpenVINO", ov_model, sample_frame, imgsz, device=args.device, warmup=args.warmup, runs=args.runs
            )
        out_bench.write_text(json.dumps(bench_results, indent=2) + "\n", encoding="utf-8")

    if not args.skip_tracking:
        tracking_model = ov_model if ov_model is not None else pt_model
        tracking_label = str(ov_dir) if ov_model is not None else args.weights
        print(f"\n[Tracking] Running ByteTrack + TemporalSignTracker ({args.weighting}, hysteresis={args.hysteresis})...")
        steady = run_tracking(
            tracking_model,
            tracking_label,
            args,
            fps,
            width,
            height,
            total_frames,
            out_video,
            out_tracks,
        )
        bench_results["steady_state_tracking"] = steady
        out_bench.write_text(json.dumps(bench_results, indent=2) + "\n", encoding="utf-8")
        print(f"  Steady-state tracking: {steady['avg_ms_per_frame']:.1f} ms/frame ({steady['fps']:.2f} FPS)")

    print("\nDone! Output directory:", args.out_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
