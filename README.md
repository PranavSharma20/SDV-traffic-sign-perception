# Edge-Deployable Traffic Sign Perception for Software-Defined Vehicles (SDVs)

A full-stack, real-time traffic sign detection, multi-frame tracking, explainability, and ROS 2 middleware pipeline built for Software-Defined Vehicles (SDVs). Trained and evaluated strictly on the official 43-class **German Traffic Sign Detection Benchmark (GTSDB)** split, this project pairs a custom **TverskyFusion-YOLO11s** architecture with **TensorRT FP16 (196.3 FPS)** and **Intel OpenVINO** edge acceleration, **ByteTrack** temporal stabilization, **Detection HiResCAM** visual explainability, and a live two-node **ROS 2 Jazzy** ADAS advisory stack.

---

## System Architecture

```mermaid
flowchart LR
    subgraph Data["1. Data & Training (Kaggle T4)"]
        A[GTSDB 43 Classes<br/>540 Train / 60 Val / 300 Test] --> B[Sign-Safe Augmentation<br/>fliplr=0.0, 1280px]
        B --> C[Custom DetectionTrainer<br/>TverskyFusion in C3k2]
    end

    subgraph Edge["2. Edge Acceleration"]
        C --> D1[TensorRT FP16<br/>T4 GPU: 5.1 ms / 196.3 FPS]
        C --> D2[OpenVINO CPU<br/>i5-8350U: 234 ms / 4.27 FPS]
    end

    subgraph Perception["3. Video Perception & XAI"]
        D2 --> E[ByteTrack + 7-Frame<br/>Majority Vote Smoothing]
        C --> F[Detection HiResCAM<br/>P3 + P4 Neck Saliency]
    end

    subgraph ROS2["4. ROS 2 Jazzy Middleware (WSL 2)"]
        E --> G[sign_perception_node<br/>24 Hz Publisher]
        G -->|/sdv/perception/traffic_signs<br/>vision_msgs/Detection2DArray| H[sdv_safety_monitor<br/>ADAS Decision Node]
        H -->|/sdv/planning/sign_advisory<br/>std_msgs/String JSON| I[MCAP ROS 2 Bag<br/>255 msgs / 9.92s]
    end
```

---

## Key Research & Engineering Contributions

Rather than running an off-the-shelf detector, this project audited and extended **Tversky-YOLO (Ben-Abbou et al., 2026)** at an edge-deployable `YOLO11s` scale (`9.44M` parameters). Four critical implementation gaps in the public reference code were identified and resolved:

1. **Backbone Patch Mismatch (`C2f` vs. `C3k2`):** YOLO11 replaces `C2f` blocks with `C3k2` blocks; the original patching script silently skipped backbone injection. A custom Ultralytics `DetectionTrainer` subclass (`tversky_fusion_yolo.py`) was engineered to inject `TverskyFusion` directly into `C3k2` residual paths *after* model construction.
2. **Silent Head Overwrite Prevention:** Patching the `Detect` head prior to `model.train()` caused Ultralytics to rebuild a standard `Conv2d` head when overriding `nc=80` to `43`. Post-build injection inside `DetectionTrainer` preserves custom layers throughout training.
3. **High-Resolution Small-Object Scaling:** Native GTSDB images (`1360x800`) shrink distant signs below `16x16` pixels at `640x640`. Scaling to `1280x1280` (`768x1280` rectangular inference) boosted test `mAP@0.5` by **+27.3 points** (`0.660` to `0.933`).
4. **Traffic-Sign-Safe Augmentation & Stability:** Disabled horizontal flipping (`fliplr=0.0`, `flipud=0.0`) to preserve directional arrow semantics and speed-limit numerals, stabilized Tversky log-odds in FP32 autocast, removed duplicate `AdamW` parameters, and reformulated prototype distances via exact $O(N \cdot K)$ `torch.cdist`.

---

## Benchmark Results

### 1. Official GTSDB Test Set (300 Untouched Images, 361 Sign Instances)

All models were trained with identical seeds (`seed=0`) and `AdamW` optimization.

| Model Variant | Resolution | Precision | Recall | mAP@0.5 | mAP@0.5:0.95 | Latency (T4) | Parameters |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `YOLO11s` Baseline | `640x640` | 0.652 | 0.580 | 0.660 | 0.574 | 6.4 ms | 9.44M |
| `Tversky-YOLO11s` (Full Head + Fusion) | `640x640` | 0.534 | 0.524 | 0.448 | 0.395 | 10.3 ms | 9.56M |
| **`YOLO11s` Baseline (Sign-Safe Aug)** | **`1280x1280`** | **0.932** | 0.831 | **0.933** | **0.788** | **36.6 ms** | **9.44M** |
| **`TverskyFusion-YOLO11s` (True `C3k2`)** | **`1280x1280`** | 0.928 | **0.874** | 0.925 | 0.775 | 38.1 ms | 9.44M (+2) |
| **`YOLO11s` Baseline (TensorRT FP16)** | **`768x1280`** | — | — | **0.932** | **0.781** | **5.1 ms** | **9.44M** |

**Safety-Critical Recall Insight:** Injecting just **2 learnable asymmetric gating parameters** into `C3k2` residual paths improved **Recall by +4.3%** (`0.831` to `0.874`) with virtually identical Precision (`0.928` vs. `0.932`). The learned parameters converged to $\alpha = 0.3160 < \beta = 0.5399$, mathematically confirming an asymmetric penalty against false negatives (missed signs)—the highest-risk failure mode in ADAS perception.

### 2. Edge Runtime Comparison (`768x1280` Input)

| Hardware | Runtime | Latency / Frame | Throughput | Notes |
| :--- | :--- | :---: | :---: | :--- |
| NVIDIA Tesla T4 GPU | PyTorch FP32 | 36.6 ms | 27.3 FPS | Training & baseline validation |
| **NVIDIA Tesla T4 GPU** | **TensorRT FP16** | **5.1 ms** | **196.3 FPS** | **7.2x speedup; 0.932 mAP@0.5** |
| Intel Core i5-8350U CPU | PyTorch CPU | 403.2 ms | 2.48 FPS | Unoptimized laptop CPU |
| Intel Core i5-8350U CPU | ONNX Runtime CPU | 697.5 ms | 1.43 FPS | `best_baseline_y11s_1280.onnx` (36.5 MB) |
| **Intel Core i5-8350U CPU** | **OpenVINO CPU (Steady-State)** | **234.4 ms** | **4.27 FPS** | **1.7x faster than PyTorch CPU** *(incl. ByteTrack + I/O)* |

---

## Real-World Dashcam Evaluation & Explainability

Running the `1280` OpenVINO model with **ByteTrack** and a 7-frame majority-vote smoother on a 10-second German urban dashcam clip (`clip.mp4`, 240 frames @ 24 FPS) surfaced key deployment insights:

* **Multi-Scale Tracking:** Simultaneously tracked close-range signs (`speed_limit_30` at `0.90`, `give_way` at `0.86`) and distant small signs (`priority_road` held for 97 frames, `no_entry` across the intersection held for 35 frames).
* **Temporal False-Positive Rejection:** A 1-frame false detection on the windshield's green emissions sticker (*Umweltplakette*) was flagged as tentative and suppressed by the 2-hit confirmation filter.
* **Out-of-Distribution (OOD) Discovery:** German Sign 286 (*No Parking / Restricted Stopping*) is absent from GTSDB's 43 classes, causing the closed-set detector to map it onto its nearest circular blue class (`keep_right`). Documenting this motivates open-set rejection thresholds in production SDVs.
* **Detection HiResCAM (`outputs/gradcam/`):** Backpropagating sign-class probabilities from `Detect.cv3` to the P3/P4 neck layers (`16, 19`) produces crisp, background-free heatmaps locked directly onto traffic signs—and stays completely dark on negative-control highway scenes with zero signs.

---

## Repository Structure

```text
sign_project/
├── best_baseline_y11s_1280.pt           # Trained YOLO11s Baseline (0.933 mAP50)
├── best_tverskyfusion_y11s_1280.pt      # Trained TverskyFusion-YOLO11s (0.874 Recall)
├── best_baseline_y11s_1280.onnx         # Exported ONNX (768x1280, 36.5 MB)
├── best_baseline_y11s_1280_openvino_model/ # Exported OpenVINO IR (768x1280)
├── tversky_fusion_yolo.py               # Custom C3k2 TverskyFusion & DetectionTrainer
├── run_stage4_local.py                  # CPU OpenVINO benchmark + ByteTrack video pipeline
├── run_stage5_hirescam.py               # Side-by-side Detection HiResCAM generator
├── stage3_1280_results.json             # Kaggle T4 PyTorch + TensorRT FP16 metrics
├── clip.mp4                             # 10s German urban dashcam test video
├── ros2_pkg/
│   └── sdv_sign_perception/             # ROS 2 Jazzy package (publisher, monitor, launch)
└── outputs/
    ├── clip_y11s_1280_tracked.mp4       # Annotated ByteTrack dashcam video
    ├── clip_tracks_1280.json            # Timestamped, temporally smoothed sign tracks
    ├── cpu_benchmark_y11s_1280.json     # Intel i5-8350U CPU latency benchmarks
    ├── gradcam/                         # Side-by-side HiResCAM comparison PNGs
    └── ros2_bag_sdv_demo/               # Recorded MCAP ROS 2 bag (255 messages, 9.92s)
```

---

## Quickstart & Reproduction

### 1. Local Dashcam Tracking & OpenVINO Benchmark (Windows)

```cmd
cd C:\Users\2005p\sign_project
venv\Scripts\activate
python run_stage4_local.py
```

### 2. Side-by-Side Detection HiResCAM Explainability

```cmd
python run_stage5_hirescam.py
```

### 3. Live ROS 2 Jazzy SDV Middleware (Ubuntu 24.04 / WSL 2)

```bash
cd ~/ros2_ws
source /opt/ros/jazzy/setup.bash
source install/setup.bash

# Launch both perception publisher (24 Hz) and ADAS safety monitor
ros2 launch sdv_sign_perception sdv_perception.launch.py
```

**Replay the Recorded MCAP Bag:**

```bash
ros2 bag info /mnt/c/Users/2005p/sign_project/outputs/ros2_bag_sdv_demo
ros2 bag play /mnt/c/Users/2005p/sign_project/outputs/ros2_bag_sdv_demo
```

---

## References

* Ben-Abbou et al. (2026). *Tversky-YOLO: Asymmetric Similarity Gating for Object Detection*.
* Houben et al. (2013). *Detection of Traffic Signs in Real-World Images: The German Traffic Sign Detection Benchmark (GTSDB)*.
* Ultralytics YOLO11 & ByteTrack Multi-Object Tracking.