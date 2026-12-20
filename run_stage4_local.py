import collections
import json
import os
import time
import cv2
from ultralytics import YOLO

os.makedirs("outputs", exist_ok=True)

PT_WEIGHTS = "best_baseline_y11s_1280.pt"
ONNX_WEIGHTS = "best_baseline_y11s_1280.onnx"
OV_DIR = "best_baseline_y11s_1280_openvino_model"
VIDEO_PATH = "clip.mp4"
OUT_VIDEO = "outputs/clip_y11s_1280_tracked.mp4"
OUT_TRACKS = "outputs/clip_tracks_1280.json"
OUT_BENCH = "outputs/cpu_benchmark_y11s_1280.json"
IMGSZ = (768, 1280)

# 1. Grab one real dashcam frame for benchmarking
cap = cv2.VideoCapture(VIDEO_PATH)
assert cap.isOpened(), f"Could not open {VIDEO_PATH}"
fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
ok, sample_frame = cap.read()
cap.release()
assert ok, "Could not read first frame from clip.mp4"
print(f"Video: {VIDEO_PATH} ({w}x{h} @ {fps:.1f} FPS, {total_frames} frames)")

# 2. Export ONNX and OpenVINO at exact (768, 1280) shape (matches Kaggle TensorRT)
pt_model = YOLO(PT_WEIGHTS)
if not os.path.exists(ONNX_WEIGHTS):
    print("\n[Export] Exporting ONNX (768x1280)...")
    pt_model.export(format="onnx", imgsz=IMGSZ, simplify=True)
if not os.path.exists(OV_DIR):
    print("\n[Export] Exporting OpenVINO (768x1280)...")
    pt_model.export(format="openvino", imgsz=IMGSZ)

# 3. CPU Latency Benchmark (3 warmup + 10 timed runs to avoid laptop thermal throttling)
def bench_cpu(label, model_obj, warmup=3, runs=10):
    for _ in range(warmup):
        model_obj.predict(sample_frame, imgsz=IMGSZ, device="cpu", verbose=False)
    times_ms = []
    for _ in range(runs):
        t0 = time.perf_counter()
        model_obj.predict(sample_frame, imgsz=IMGSZ, device="cpu", verbose=False)
        times_ms.append((time.perf_counter() - t0) * 1000.0)
    avg_ms = sum(times_ms) / len(times_ms)
    print(f"  {label:<18}: {avg_ms:7.1f} ms/frame ({1000.0 / avg_ms:4.2f} FPS)")
    return {"avg_ms": round(avg_ms, 2), "fps": round(1000.0 / avg_ms, 2)}

print("\n[Benchmark] Intel CPU Inference @ 768x1280:")
onnx_model = YOLO(ONNX_WEIGHTS, task="detect")
ov_model = YOLO(OV_DIR, task="detect")

bench_results = {
    "imgsz": list(IMGSZ),
    "pytorch_cpu": bench_cpu("PyTorch CPU", pt_model),
    "onnx_cpu": bench_cpu("ONNX Runtime CPU", onnx_model),
    "openvino_cpu": bench_cpu("OpenVINO CPU", ov_model),
}
with open(OUT_BENCH, "w") as f:
    json.dump(bench_results, f, indent=2)

# 4. Run ByteTrack + Temporal Smoothing on clip.mp4 using OpenVINO
print("\n[Tracking] Running ByteTrack + temporal smoothing on clip.mp4...")
writer = cv2.VideoWriter(OUT_VIDEO, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
track_history = collections.defaultdict(lambda: collections.deque(maxlen=7))
track_hits = collections.Counter()
frames_log = []
unique_signs = collections.Counter()

t_start = time.perf_counter()
results_gen = ov_model.track(
    source=VIDEO_PATH,
    tracker="bytetrack.yaml",
    imgsz=IMGSZ,
    conf=0.25,
    iou=0.50,
    device="cpu",
    persist=True,
    stream=True,
    verbose=False,
)

for frame_idx, r in enumerate(results_gen):
    frame = r.orig_img.copy()
    frame_dets = []

    if r.boxes is not None and len(r.boxes) > 0:
        boxes_xyxy = r.boxes.xyxy.cpu().numpy()
        confs = r.boxes.conf.cpu().numpy()
        clss = r.boxes.cls.cpu().numpy().astype(int)
        ids = r.boxes.id.cpu().numpy().astype(int) if r.boxes.id is not None else [-1] * len(clss)

        for (x1, y1, x2, y2), conf, raw_cls, tid in zip(boxes_xyxy, confs, clss, ids):
            if tid >= 0:
                track_history[tid].append(int(raw_cls))
                track_hits[tid] += 1
                stable_cls = collections.Counter(track_history[tid]).most_common(1)[0][0]
                confirmed = track_hits[tid] >= 2
            else:
                stable_cls = int(raw_cls)
                confirmed = False

            name = ov_model.names[stable_cls]
            if confirmed:
                unique_signs[f"ID{tid}:{name}"] += 1

            color = (0, 220, 0) if confirmed else (0, 215, 255)
            ix1, iy1, ix2, iy2 = int(x1), int(y1), int(x2), int(y2)
            cv2.rectangle(frame, (ix1, iy1), (ix2, iy2), color, 2)
            label = f"ID:{tid} {name} {conf:.2f}" if tid >= 0 else f"{name} {conf:.2f}"
            cv2.putText(frame, label, (ix1, max(20, iy1 - 6)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2, cv2.LINE_AA)

            frame_dets.append({
                "track_id": int(tid),
                "class_id": int(stable_cls),
                "class_name": name,
                "confidence": round(float(conf), 3),
                "confirmed": confirmed,
                "bbox_xyxy": [ix1, iy1, ix2, iy2],
            })

    writer.write(frame)
    frames_log.append({
        "frame": frame_idx,
        "timestamp_s": round(frame_idx / fps, 3),
        "detections": frame_dets,
    })

    if (frame_idx + 1) % 25 == 0 or (frame_idx + 1) == total_frames:
        elapsed = time.perf_counter() - t_start
        print(f"  Processed {frame_idx + 1}/{total_frames} frames ({elapsed:.1f}s elapsed)")

writer.release()

summary = {
    "model": OV_DIR,
    "video": VIDEO_PATH,
    "resolution": [w, h],
    "fps": fps,
    "total_frames": len(frames_log),
    "confirmed_tracks": dict(unique_signs),
    "frames": frames_log,
}
with open(OUT_TRACKS, "w") as f:
    json.dump(summary, f, indent=2)

print("\nDone! Saved:")
print(f"  - {OUT_BENCH}")
print(f"  - {OUT_VIDEO}")
print(f"  - {OUT_TRACKS}")
print(f"Confirmed sign tracks ({len(unique_signs)}):", dict(unique_signs))