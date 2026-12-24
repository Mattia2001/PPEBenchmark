# W8A32 per-tensor: full frozen-test AP estimate on Motorola

This is an **on-device estimate**, computed from 1107 frozen-test images and 3446 annotations per run. Inference ran through LiteRT 2.2.0 CompiledModel on the Motorola Edge 60 Pro. The Android RGB/square-letterbox pipeline generated predictions using confidence 0.001, class-aware NMS IoU 0.7, and max 300 detections; Ultralytics 8.4.112 `ap_per_class` computed AP at IoU 0.50:0.95. The Android pipeline is not identical to the notebook's Ultralytics host validation, so compare each candidate with its *same-device, same-backend* FP32 control, not directly with host mAP.

| Model | Backend | FP32 mAP50–95 | W8A32 mAP50–95 | Delta | FP32 mAP50 | W8A32 mAP50 |
|---|---|---:|---:|---:|---:|---:|
| yolo26n_640 | NPU | 0.4619 | 0.4481 | -0.0138 | 0.7587 | 0.7575 |
| yolo26n_640 | GPU | 0.4613 | 0.4476 | -0.0137 | 0.7589 | 0.7565 |
| yolo11n_640 | NPU | 0.4550 | 0.4511 | -0.0040 | 0.7504 | 0.7503 |
| yolo11n_640 | GPU | 0.4543 | 0.4506 | -0.0037 | 0.7513 | 0.7505 |
| yolo26n_960 | NPU | 0.4916 | 0.4792 | -0.0125 | 0.7958 | 0.7940 |
| yolo26n_960 | GPU | 0.4910 | 0.4794 | -0.0116 | 0.7963 | 0.7950 |

The per-class results, precise values, artifact hashes and raw predictions are preserved in `predictions/`. This is not an acquisition baseline (no camera, network or E2E latency). Placement evidence is documented separately.
