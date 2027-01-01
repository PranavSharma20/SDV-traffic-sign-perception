"""Side-by-side (or single-model) Detection HiResCAM explainability generator with EBPG faithfulness metric."""

from __future__ import annotations

import argparse
import glob
import json
import os
from collections.abc import Sequence
from pathlib import Path
from typing import Any

DEFAULT_IMGSZ = (768, 1280)  # (H, W)
DEFAULT_TARGET_LAYERS = (16, 19)  # P3 (small signs) + P4 (medium signs) neck outputs


def parse_int_list(raw: str) -> tuple[int, ...]:
    """Parse a comma-separated list of integers."""
    values = [item.strip() for item in raw.split(",") if item.strip()]
    if not values:
        raise argparse.ArgumentTypeError("Expected at least one integer.")
    try:
        return tuple(int(v) for v in values)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"Invalid integer list: {raw!r}") from exc


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", default="best_baseline_y11s_1280.pt", help="Baseline .pt checkpoint")
    parser.add_argument(
        "--tversky",
        default="best_tverskyfusion_y11s_1280.pt",
        help="Optional TverskyFusion .pt checkpoint (pass '' for single-model mode)",
    )
    parser.add_argument("--video", default="clip.mp4", help="Optional dashcam video to sample frames from")
    parser.add_argument("--frames", type=parse_int_list, default=(10, 170, 225), help="Comma-separated frame indices")
    parser.add_argument("--images", nargs="*", default=None, help="Explicit image paths or glob patterns")
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/gradcam"), help="Output directory for PNGs")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto", help="Compute device")
    parser.add_argument("--imgsz", nargs=2, type=int, default=list(DEFAULT_IMGSZ), metavar=("H", "W"))
    parser.add_argument("--conf", type=float, default=0.25, help="Detection confidence threshold")
    parser.add_argument("--iou", type=float, default=0.50, help="NMS IoU threshold")
    parser.add_argument(
        "--layers",
        type=parse_int_list,
        default=DEFAULT_TARGET_LAYERS,
        help="Comma-separated neck layer indices for HiResCAM",
    )
    parser.add_argument("--save-metrics", type=Path, default=None, help="Optional JSON output for EBPG metrics")
    return parser.parse_args(argv)


def resolve_device(requested: str) -> str:
    """Resolve 'auto' to 'cuda' if available, else 'cpu'."""
    if requested != "auto":
        return requested
    import torch

    return "cuda" if torch.cuda.is_available() else "cpu"


def compute_box_energy_ratio(cam_map: Any, boxes_xyxy: Sequence[Sequence[float]]) -> float:
    """Compute Energy-Based Pointing Game (EBPG): fraction of saliency energy inside predicted boxes.

    Uses a union mask so overlapping boxes never double-count energy above 1.0.
    """
    import numpy as np

    cam = np.asarray(cam_map, dtype=np.float32)
    if cam.ndim != 2 or cam.size == 0 or not boxes_xyxy:
        return 0.0
    cam = np.maximum(cam, 0.0)
    total_energy = float(cam.sum())
    if total_energy <= 1e-8:
        return 0.0

    h, w = cam.shape
    mask = np.zeros((h, w), dtype=bool)
    for box in boxes_xyxy:
        x1 = int(np.clip(np.floor(box[0]), 0, w))
        y1 = int(np.clip(np.floor(box[1]), 0, h))
        x2 = int(np.clip(np.ceil(box[2]), 0, w))
        y2 = int(np.clip(np.ceil(box[3]), 0, h))
        if x2 > x1 and y2 > y1:
            mask[y1:y2, x1:x2] = True

    if not mask.any():
        return 0.0
    return float(cam[mask].sum() / total_energy)


def letterbox_exact(img_bgr: Any, new_shape: tuple[int, int] = DEFAULT_IMGSZ):
    import cv2

    h, w = img_bgr.shape[:2]
    nh, nw = new_shape
    scale = min(nh / h, nw / w)
    rw, rh = int(round(w * scale)), int(round(h * scale))
    resized = cv2.resize(img_bgr, (rw, rh), interpolation=cv2.INTER_LINEAR)
    top = (nh - rh) // 2
    bottom = nh - rh - top
    left = (nw - rw) // 2
    right = nw - rw - left
    padded = cv2.copyMakeBorder(
        resized, top, bottom, left, right, cv2.BORDER_CONSTANT, value=(114, 114, 114)
    )
    return padded, (top, bottom, left, right)


def run_hirescam(
    model: Any,
    img_bgr: Any,
    imgsz: tuple[int, int] = DEFAULT_IMGSZ,
    target_layers: tuple[int, ...] = DEFAULT_TARGET_LAYERS,
    conf: float = 0.25,
    iou: float = 0.50,
    device: str = "cpu",
) -> tuple[Any, int, float]:
    import cv2
    import numpy as np
    import torch
    import torch.nn.functional as F

    padded, (top, bottom, left, right) = letterbox_exact(img_bgr, imgsz)
    nh, nw = imgsz

    # 1. Standard Ultralytics prediction for exact boxes & detected class IDs
    res = model.predict(padded, imgsz=imgsz, conf=conf, iou=iou, device=device, verbose=False)[0]
    det_classes = (
        sorted(set(res.boxes.cls.cpu().numpy().astype(int).tolist()))
        if (res.boxes is not None and len(res.boxes) > 0)
        else []
    )

    oh, ow = img_bgr.shape[:2]
    y2_crop = nh - bottom if bottom > 0 else nh
    x2_crop = nw - right if right > 0 else nw
    sx = ow / max(1, x2_crop - left)
    sy = oh / max(1, y2_crop - top)

    mapped_boxes: list[tuple[int, int, int, int]] = []
    det_labels: list[str] = []
    if res.boxes is not None and len(res.boxes) > 0:
        for box, score, cls_id in zip(
            res.boxes.xyxy.cpu().numpy(),
            res.boxes.conf.cpu().numpy(),
            res.boxes.cls.cpu().numpy().astype(int),
        ):
            x1 = int(np.clip((box[0] - left) * sx, 0, ow - 1))
            y1 = int(np.clip((box[1] - top) * sy, 0, oh - 1))
            x2 = int(np.clip((box[2] - left) * sx, 0, ow - 1))
            y2 = int(np.clip((box[3] - top) * sy, 0, oh - 1))
            mapped_boxes.append((x1, y1, x2, y2))
            det_labels.append(f"{model.names[cls_id]} {score:.2f}")

    # 2. If signs were detected, compute exact Detection HiResCAM via backprop from Detect.cv3
    ebpg = 0.0
    if det_classes:
        torch_device = torch.device(device)
        net = model.model.to(torch_device).eval().float()
        seq = net.model
        detect = seq[-1]

        acts: dict[int, Any] = {}
        cls_logits: list[Any] = []
        hooks = []

        for idx in target_layers:
            if not (0 <= idx < len(seq)):
                raise IndexError(f"Target layer index {idx} out of bounds for model with {len(seq)} layers")

            def _make_act_hook(layer_idx: int):
                def _hook(_mod, _inp, out):
                    t = out[0] if isinstance(out, (tuple, list)) else out
                    t.retain_grad()
                    acts[layer_idx] = t

                return _hook

            hooks.append(seq[idx].register_forward_hook(_make_act_hook(idx)))

        for i in range(detect.nl):
            def _cls_hook(_mod, _inp, out):
                cls_logits.append(out)

            hooks.append(detect.cv3[i][-1].register_forward_hook(_cls_hook))

        img_rgb = cv2.cvtColor(padded, cv2.COLOR_BGR2RGB)
        x = (
            torch.from_numpy(img_rgb).permute(2, 0, 1).unsqueeze(0).float().to(torch_device) / 255.0
        ).requires_grad_(True)

        try:
            with torch.enable_grad():
                net.zero_grad(set_to_none=True)
                net(x)

                # Keep score on the same device as the activations (fixes CPU/CUDA mismatch)
                score_acc = torch.zeros((), device=x.device)
                for logits in cls_logits:
                    probs = torch.sigmoid(logits[0])  # [K, H, W]
                    for c in det_classes:
                        p = probs[c]
                        hot = p[p > 0.20]
                        score_acc = score_acc + (hot.sum() if hot.numel() > 0 else p.max())

                score_acc.backward()

            fused_cam = np.zeros((nh, nw), dtype=np.float32)
            for idx in target_layers:
                act = acts[idx].detach()[0]  # [C, H, W]
                grad = acts[idx].grad.detach()[0]  # [C, H, W]
                cam = F.relu((grad * act).sum(dim=0)).cpu().numpy()
                if cam.max() > 1e-8:
                    cam = cam / cam.max()
                fused_cam += cv2.resize(cam, (nw, nh), interpolation=cv2.INTER_CUBIC)

            if fused_cam.max() > 1e-8:
                fused_cam = np.clip(fused_cam / fused_cam.max(), 0.0, 1.0)
        finally:
            for h in hooks:
                h.remove()
            net.zero_grad(set_to_none=True)

        cam_cropped = cv2.resize(fused_cam[top:y2_crop, left:x2_crop], (ow, oh))
        ebpg = compute_box_energy_ratio(cam_cropped, mapped_boxes)
        heatmap = cv2.applyColorMap(np.uint8(255 * cam_cropped), cv2.COLORMAP_JET)

        # Saliency-masked blending: keep background crisp, light up only sign-focused regions
        alpha = np.clip((cam_cropped - 0.12) / 0.88, 0.0, 1.0)[..., None] * 0.72
        overlay = np.uint8(img_bgr.astype(np.float32) * (1.0 - alpha) + heatmap.astype(np.float32) * alpha)
    else:
        overlay = img_bgr.copy()

    # 3. Draw crisp boxes with dark backing pill for readability
    for (x1, y1, x2, y2), label in zip(mapped_boxes, det_labels):
        cv2.rectangle(overlay, (x1, y1), (x2, y2), (0, 255, 0), 2)
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
        ty = max(th + 6, y1 - 6)
        cv2.rectangle(overlay, (x1, ty - th - 4), (x1 + tw + 6, ty + 4), (0, 0, 0), -1)
        cv2.putText(overlay, label, (x1 + 3, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 0), 2, cv2.LINE_AA)

    return overlay, len(mapped_boxes), ebpg


def add_banner(img: Any, title: str) -> Any:
    import cv2
    import numpy as np

    _, w = img.shape[:2]
    banner = np.zeros((46, w, 3), dtype=np.uint8)
    cv2.putText(banner, title, (14, 31), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (255, 255, 255), 2, cv2.LINE_AA)
    return np.vstack([banner, img])


def collect_samples(args: argparse.Namespace) -> list[tuple[str, Any]]:
    import cv2

    samples: list[tuple[str, Any]] = []
    if args.video and os.path.isfile(args.video):
        cap = cv2.VideoCapture(args.video)
        if not cap.isOpened():
            print(f"[WARN] Could not open video: {args.video}")
        else:
            try:
                for f_idx in args.frames:
                    cap.set(cv2.CAP_PROP_POS_FRAMES, f_idx)
                    ok, frm = cap.read()
                    if ok:
                        samples.append((f"clip_f{f_idx:03d}", frm))
                    else:
                        print(f"[WARN] Could not read frame {f_idx} from {args.video}")
            finally:
                cap.release()

    image_paths: list[str] = []
    if args.images:
        for pattern in args.images:
            matches = sorted(glob.glob(pattern, recursive=True))
            image_paths.extend(matches if matches else [pattern])
    else:
        test_imgs = sorted(
            glob.glob("datasets/**/images/test/*.jpg", recursive=True)
            + glob.glob("datasets/**/images/test/*.png", recursive=True)
            + glob.glob("data/**/images/test/*.jpg", recursive=True)
            + glob.glob("data/**/images/test/*.png", recursive=True)
        )
        if test_imgs:
            for k in (len(test_imgs) // 6, len(test_imgs) // 2, (5 * len(test_imgs)) // 6):
                image_paths.append(test_imgs[k])

    for p in image_paths:
        frm = cv2.imread(p)
        if frm is not None:
            stem = Path(p).stem
            samples.append((f"img_{stem}", frm))
        else:
            print(f"[WARN] Could not read image: {p}")

    return samples


def main(argv: list[str] | None = None) -> int:
    import cv2
    import numpy as np
    from ultralytics import YOLO

    import tversky_fusion_yolo  # noqa: F401  # needed for checkpoint unpickling

    args = parse_args(argv)
    device = resolve_device(args.device)
    imgsz = (int(args.imgsz[0]), int(args.imgsz[1]))
    args.output_dir.mkdir(parents=True, exist_ok=True)

    if not os.path.isfile(args.baseline):
        raise SystemExit(f"Baseline weights not found: {args.baseline}")
    base_model = YOLO(args.baseline)

    compare_mode = bool(args.tversky)
    tfus_model = None
    if compare_mode:
        if not os.path.isfile(args.tversky):
            raise SystemExit(f"TverskyFusion weights not found: {args.tversky} (pass --tversky '' for single-model mode)")
        tfus_model = YOLO(args.tversky)

    samples = collect_samples(args)
    if not samples:
        raise SystemExit("No input frames or images found. Provide --video or --images.")

    print(f"Generating Detection HiResCAM visuals for {len(samples)} sample(s) on device={device}...")
    metrics_rows: list[dict[str, Any]] = []

    for tag, frm in samples:
        left_img, n_base, ebpg_base = run_hirescam(
            base_model, frm, imgsz=imgsz, target_layers=args.layers, conf=args.conf, iou=args.iou, device=device
        )
        left_panel = add_banner(left_img, f"Baseline | {n_base} dets | EBPG={ebpg_base:.2f}")
        row: dict[str, Any] = {
            "sample": tag,
            "baseline": {"detections": n_base, "ebpg": round(ebpg_base, 4)},
        }

        if compare_mode and tfus_model is not None:
            right_img, n_tfus, ebpg_tfus = run_hirescam(
                tfus_model, frm, imgsz=imgsz, target_layers=args.layers, conf=args.conf, iou=args.iou, device=device
            )
            right_panel = add_banner(right_img, f"TverskyFusion | {n_tfus} dets | EBPG={ebpg_tfus:.2f}")
            h, w = left_panel.shape[:2]
            scale = 960.0 / w
            lp = cv2.resize(left_panel, (960, int(h * scale)))
            rp = cv2.resize(right_panel, (960, int(h * scale)))
            combined = np.hstack([lp, np.full((lp.shape[0], 6, 3), 255, dtype=np.uint8), rp])
            row["tversky_fusion"] = {"detections": n_tfus, "ebpg": round(ebpg_tfus, 4)}
            out_path = args.output_dir / f"hirescam_{tag}.png"
            print(
                f"  Saved {out_path} (Baseline: {n_base} dets, EBPG={ebpg_base:.3f} | "
                f"TverskyFusion: {n_tfus} dets, EBPG={ebpg_tfus:.3f})"
            )
        else:
            combined = left_panel
            out_path = args.output_dir / f"hirescam_{tag}.png"
            print(f"  Saved {out_path} (Baseline: {n_base} dets, EBPG={ebpg_base:.3f})")

        cv2.imwrite(str(out_path), combined)
        metrics_rows.append(row)

    if args.save_metrics is not None:
        args.save_metrics.parent.mkdir(parents=True, exist_ok=True)
        args.save_metrics.write_text(json.dumps({"device": device, "results": metrics_rows}, indent=2) + "\n", encoding="utf-8")
        print(f"Saved metrics to {args.save_metrics}")

    print(f"\nDone! Inspect outputs in {args.output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
