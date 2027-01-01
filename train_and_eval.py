"""Reproducible Stage 2/3 training & evaluation CLI for GTSDB traffic sign detectors.

Enforces traffic-sign-safe augmentation (fliplr=0.0, flipud=0.0), deterministic seeding,
and AdamW optimization across baseline YOLO11s, TverskyFusion-YOLO11s, and Tversky-YOLO11s.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--variant",
        choices=("baseline", "tversky_fusion", "tversky_full"),
        default="tversky_fusion",
        help="Model architecture variant to train and evaluate",
    )
    parser.add_argument("--data", required=True, help="Path to gtsdb43.yaml dataset config")
    parser.add_argument("--model", default="yolo11s.pt", help="Pretrained YOLO weights or YAML")
    parser.add_argument("--imgsz", type=int, default=1280, help="Square training resolution")
    parser.add_argument("--epochs", type=int, default=100, help="Number of training epochs")
    parser.add_argument("--batch", type=int, default=8, help="Batch size")
    parser.add_argument("--seed", type=int, default=0, help="Random seed")
    parser.add_argument("--device", default="0", help="Training/validation device (e.g. 0 or cpu)")
    parser.add_argument("--init-alpha", type=float, default=0.3, help="Initial Tversky alpha (FP weight)")
    parser.add_argument("--init-beta", type=float, default=0.7, help="Initial Tversky beta (FN weight)")
    parser.add_argument("--feat-dim", type=int, default=256, help="Projection dim for tversky_full head")
    parser.add_argument("--project", default="runs/gtsdb", help="Output directory for Ultralytics runs")
    parser.add_argument("--name", default=None, help="Run name (defaults to <variant>_<imgsz>_s<seed>)")
    parser.add_argument("--eval-split", default="test", choices=("val", "test"), help="Split for final eval")
    parser.add_argument(
        "--export-trt",
        action="store_true",
        help="Export best weights to FP16 TensorRT at 768x1280 and benchmark on eval split",
    )
    parser.add_argument("--out-json", type=Path, default=None, help="Optional JSON path for evaluation metrics")
    return parser.parse_args(argv)


def build_train_kwargs(args: argparse.Namespace) -> dict[str, Any]:
    """Build Ultralytics DetectionTrainer overrides enforcing sign-safe augmentation."""
    if args.imgsz <= 0:
        raise ValueError(f"imgsz must be positive, got {args.imgsz}")
    if args.epochs <= 0:
        raise ValueError(f"epochs must be positive, got {args.epochs}")
    if args.batch <= 0:
        raise ValueError(f"batch must be positive, got {args.batch}")

    run_name = args.name or f"{args.variant}_{args.imgsz}_s{args.seed}"
    return {
        "model": args.model,
        "data": args.data,
        "imgsz": args.imgsz,
        "epochs": args.epochs,
        "batch": args.batch,
        "seed": args.seed,
        "deterministic": True,
        "device": args.device,
        "optimizer": "AdamW",
        "fliplr": 0.0,
        "flipud": 0.0,
        "project": args.project,
        "name": run_name,
    }


def _collect_metrics(val_res: Any, model: Any) -> dict[str, Any]:
    speed = getattr(val_res, "speed", {}) or {}
    net = getattr(model, "model", model)
    return {
        "precision": float(val_res.box.mp),
        "recall": float(val_res.box.mr),
        "mAP50": float(val_res.box.map50),
        "mAP50_95": float(val_res.box.map),
        "inf_ms": float(speed.get("inference", 0.0)),
        "params": int(sum(p.numel() for p in net.parameters())),
    }


def main(argv: list[str] | None = None) -> int:
    from ultralytics import YOLO
    from ultralytics.models.yolo.detect import DetectionTrainer

    import tversky_fusion_yolo
    import tversky_yolo

    args = parse_args(argv)
    overrides = build_train_kwargs(args)

    if args.variant == "baseline":
        trainer_cls = DetectionTrainer
    elif args.variant == "tversky_fusion":
        trainer_cls = tversky_fusion_yolo.make_tversky_fusion_trainer(
            init_alpha=args.init_alpha,
            init_beta=args.init_beta,
        )
    else:
        trainer_cls = tversky_yolo.make_tversky_detection_trainer(
            feat_dim=args.feat_dim,
            init_alpha=args.init_alpha,
            init_beta=args.init_beta,
        )

    trainer = trainer_cls(overrides=overrides)
    trainer.train()

    best_pt = Path(trainer.save_dir) / "weights" / "best.pt"
    eval_model = YOLO(str(best_pt))
    val_res = eval_model.val(data=args.data, split=args.eval_split, imgsz=args.imgsz, device=args.device)

    payload: dict[str, Any] = {
        "variant": args.variant,
        "best_weights": str(best_pt),
        "imgsz": args.imgsz,
        "seed": args.seed,
        "metrics": _collect_metrics(val_res, eval_model),
    }
    tversky_params = tversky_fusion_yolo.extract_tversky_params(eval_model.model)
    if tversky_params:
        payload.update(tversky_params)

    if args.export_trt:
        engine_path = eval_model.export(format="engine", imgsz=(768, 1280), half=True, device=args.device)
        trt_model = YOLO(str(engine_path), task="detect")
        trt_res = trt_model.val(data=args.data, split=args.eval_split, imgsz=(768, 1280), device=args.device)
        trt_inf_ms = float((getattr(trt_res, "speed", {}) or {}).get("inference", 0.0))
        payload["tensorrt_fp16"] = {
            "engine_path": str(engine_path),
            "mAP50": float(trt_res.box.map50),
            "mAP50_95": float(trt_res.box.map),
            "inf_ms": trt_inf_ms,
            "fps": round(1000.0 / trt_inf_ms, 1) if trt_inf_ms > 0 else 0.0,
        }

    print(json.dumps(payload, indent=2))
    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
