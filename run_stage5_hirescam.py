import glob
import os
import cv2
import numpy as np
import torch
import torch.nn.functional as F
import tversky_fusion_yolo
from ultralytics import YOLO

os.makedirs("outputs/gradcam", exist_ok=True)

BASE_PT = "best_baseline_y11s_1280.pt"
TFUS_PT = "best_tverskyfusion_y11s_1280.pt"
IMGSZ = (768, 1280)       # (H, W)
TARGET_LAYERS = (16, 19)  # P3 (small signs) + P4 (medium signs) neck outputs


def letterbox_exact(img_bgr, new_shape=IMGSZ):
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


def run_hirescam(model, img_bgr):
    padded, (top, bottom, left, right) = letterbox_exact(img_bgr, IMGSZ)
    nh, nw = IMGSZ

    # 1. Standard Ultralytics prediction for exact boxes & detected class IDs
    res = model.predict(padded, imgsz=IMGSZ, conf=0.25, iou=0.50, device="cpu", verbose=False)[0]
    det_classes = (
        sorted(set(res.boxes.cls.cpu().numpy().astype(int).tolist()))
        if (res.boxes is not None and len(res.boxes) > 0)
        else []
    )

    oh, ow = img_bgr.shape[:2]
    y2_crop = nh - bottom if bottom > 0 else nh
    x2_crop = nw - right if right > 0 else nw

    # 2. If signs were detected, compute exact Detection HiResCAM via backprop from Detect.cv3
    if det_classes:
        net = model.model.eval().float()
        seq = net.model
        detect = seq[-1]

        acts = {}
        cls_logits = []
        hooks = []

        for idx in TARGET_LAYERS:
            def _make_act_hook(layer_idx):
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
        x = (torch.from_numpy(img_rgb).permute(2, 0, 1).unsqueeze(0).float() / 255.0).requires_grad_(True)

        try:
            with torch.enable_grad():
                net.zero_grad(set_to_none=True)
                net(x)

                # Sum positive sign probabilities for the detected classes across all FPN scales
                score = torch.tensor(0.0)
                for logits in cls_logits:
                    probs = torch.sigmoid(logits[0])  # [43, H, W]
                    for c in det_classes:
                        p = probs[c]
                        hot = p[p > 0.20]
                        score = score + (hot.sum() if hot.numel() > 0 else p.max())

                score.backward()

            fused_cam = np.zeros((nh, nw), dtype=np.float32)
            for idx in TARGET_LAYERS:
                act = acts[idx].detach()[0]       # [C, H, W]
                grad = acts[idx].grad.detach()[0] # [C, H, W]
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
        heatmap = cv2.applyColorMap(np.uint8(255 * cam_cropped), cv2.COLORMAP_JET)

        # Saliency-masked blending: keep background crisp, light up only sign-focused regions
        alpha = np.clip((cam_cropped - 0.12) / 0.88, 0.0, 1.0)[..., None] * 0.72
        overlay = np.uint8(img_bgr.astype(np.float32) * (1.0 - alpha) + heatmap.astype(np.float32) * alpha)
    else:
        overlay = img_bgr.copy()

    # 3. Draw crisp boxes with dark backing pill for readability
    n_det = 0
    sx = ow / (x2_crop - left)
    sy = oh / (y2_crop - top)
    if res.boxes is not None and len(res.boxes) > 0:
        n_det = len(res.boxes)
        for box, conf, cls_id in zip(
            res.boxes.xyxy.cpu().numpy(),
            res.boxes.conf.cpu().numpy(),
            res.boxes.cls.cpu().numpy().astype(int),
        ):
            x1 = int(np.clip((box[0] - left) * sx, 0, ow - 1))
            y1 = int(np.clip((box[1] - top) * sy, 0, oh - 1))
            x2 = int(np.clip((box[2] - left) * sx, 0, ow - 1))
            y2 = int(np.clip((box[3] - top) * sy, 0, oh - 1))
            label = f"{model.names[cls_id]} {conf:.2f}"
            cv2.rectangle(overlay, (x1, y1), (x2, y2), (0, 255, 0), 2)
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
            ty = max(th + 6, y1 - 6)
            cv2.rectangle(overlay, (x1, ty - th - 4), (x1 + tw + 6, ty + 4), (0, 0, 0), -1)
            cv2.putText(overlay, label, (x1 + 3, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 0), 2, cv2.LINE_AA)

    return overlay, n_det


def add_banner(img, title):
    _, w = img.shape[:2]
    banner = np.zeros((46, w, 3), dtype=np.uint8)
    cv2.putText(banner, title, (14, 31), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2, cv2.LINE_AA)
    return np.vstack([banner, img])


print("Loading Baseline and TverskyFusion 1280 models...")
base_model = YOLO(BASE_PT)
tfus_model = YOLO(TFUS_PT)

samples = []
cap = cv2.VideoCapture("clip.mp4")
for f_idx, tag in [
    (10, "clip_f010_speed30_priority"),
    (170, "clip_f170_school_crossing"),
    (225, "clip_f225_giveway_noentry"),
]:
    cap.set(cv2.CAP_PROP_POS_FRAMES, f_idx)
    ok, frm = cap.read()
    if ok:
        samples.append((tag, frm))
cap.release()

test_imgs = sorted(
    glob.glob("datasets/**/images/test/*.jpg", recursive=True)
    + glob.glob("datasets/**/images/test/*.png", recursive=True)
    + glob.glob("data/**/images/test/*.jpg", recursive=True)
    + glob.glob("data/**/images/test/*.png", recursive=True)
)
if test_imgs:
    for k in [len(test_imgs) // 6, len(test_imgs) // 2, (5 * len(test_imgs)) // 6]:
        p = test_imgs[k]
        frm = cv2.imread(p)
        if frm is not None:
            stem = os.path.splitext(os.path.basename(p))[0]
            samples.append((f"gtsdb_test_{stem}", frm))

print(f"Generating sign-focused HiResCAM visuals for {len(samples)} images...")
for tag, frm in samples:
    left_img, n_base = run_hirescam(base_model, frm)
    right_img, n_tfus = run_hirescam(tfus_model, frm)
    left_panel = add_banner(left_img, f"YOLO11s Baseline (1280) | {n_base} dets")
    right_panel = add_banner(right_img, f"TverskyFusion-YOLO11s (1280) | {n_tfus} dets")

    h, w = left_panel.shape[:2]
    scale = 960.0 / w
    lp = cv2.resize(left_panel, (960, int(h * scale)))
    rp = cv2.resize(right_panel, (960, int(h * scale)))
    combined = np.hstack([lp, np.full((lp.shape[0], 6, 3), 255, dtype=np.uint8), rp])

    out_path = os.path.join("outputs", "gradcam", f"hirescam_{tag}.png")
    cv2.imwrite(out_path, combined)
    print(f"  Saved {out_path} (Baseline: {n_base} dets | TverskyFusion: {n_tfus} dets)")

print("\nDone! Open outputs\\gradcam to inspect the crisp heatmaps.")