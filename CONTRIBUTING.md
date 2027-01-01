# Contributing

Thank you for contributing to **SDV-traffic-sign-perception**!

## Development Workflow

1. Fork the repository and create a focused branch off `main`.
2. Install development dependencies (Python 3.10–3.12 recommended for ML/OpenVINO wheels):
   ```bash
   pip install -e ".[dev]"
   ```
   For full local ML/edge testing:
   ```bash
   pip install -e ".[data,ml,edge,dev]"
   ```
3. Download `v1.0.0` checkpoints and demo media (optional, ignored by git):
   ```bash
   python scripts/download_release_assets.py --list
   python scripts/download_release_assets.py --dest .
   ```
4. Run lint and test checks before opening a PR:
   ```bash
   python -m compileall -q .
   ruff check .
   pytest -v tests/
   ```

## ROS 2 Jazzy Package Checks

When modifying `ros2_pkg/sdv_sign_perception/`, keep code compliant with `ament_flake8` (`--max-line-length=99`) and `ament_pep257`, and verify in a ROS 2 Jazzy workspace:

```bash
colcon build --packages-select sdv_sign_perception --symlink-install
colcon test --packages-select sdv_sign_perception
colcon test-result --verbose
```

## Critical Compatibility Rules

- **Checkpoint unpickling (`TverskyFusionBottleneck`):** Published checkpoint `best_tverskyfusion_y11s_1280.pt` serializes `tversky_fusion_yolo.TverskyFusionBottleneck`. Do **not** move or rename that class or its attributes (`cv1`, `cv2`, `_params_ref`, `eps`), and keep `import tversky_fusion_yolo` active before `YOLO(...)` loads TverskyFusion weights.
- **ROS 2 bag & topic contracts:** Preserve `/sdv/perception/traffic_signs` (`vision_msgs/msg/Detection2DArray`), `/sdv/planning/sign_advisory` (`std_msgs/msg/String` JSON with the original 8 keys), and `/sdv/perception/image_annotated` (`sensor_msgs/msg/Image`) compatibility with `outputs/ros2_bag_sdv_demo/`.
- **Benchmark honesty:** Never manually edit recorded metrics in `stage3_results.json`, `stage3_1280_results.json`, or `outputs/cpu_benchmark_y11s_1280.json`.
