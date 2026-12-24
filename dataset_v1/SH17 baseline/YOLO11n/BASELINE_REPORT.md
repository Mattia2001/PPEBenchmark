# YOLO11n SH17 baseline

## Experiment identity

- Run: `sh17_yolo11n_baseline_v2_fastio`
- Status: training and held-out test completed
- Completion time: 2026-07-30 08:35 UTC
- Architecture: YOLO11n initialized from `yolo11n.pt`
- Training: 100 epochs, image size 640, batch size 16, AMP enabled
- Seed: 42, deterministic mode enabled
- Hardware: NVIDIA Tesla T4 (14.56 GiB), CUDA 12.8, cuDNN 9.1.9
- Software: Python 3.12.13, Ultralytics 8.4.112, PyTorch 2.11.0+cu128

## Dataset contract

| ID | Class | Annotations | Images |
|---:|---|---:|---:|
| 0 | person | 13,802 | 7,617 |
| 1 | helmet | 927 | 466 |
| 2 | safety_vest | 530 | 213 |
| 3 | gloves | 2,790 | 1,321 |
| 4 | shoes | 4,560 | 1,570 |

| Split | Images | Empty negatives | Person | Helmet | Safety vest | Gloves | Shoes |
|---|---:|---:|---:|---:|---:|---:|---:|
| Train | 5,667 | 254 | 5,325 | 321 | 149 | 926 | 1,100 |
| Validation | 1,618 | 72 | 1,526 | 93 | 42 | 260 | 307 |
| Test | 814 | 37 | 766 | 52 | 22 | 135 | 163 |

The exact split and preprocessing artifacts are fingerprinted in
`experiments/sh17_yolo11n_baseline_v2_fastio/metadata/experiment_config.yaml`. They must
remain unchanged for later model comparisons.

## Model selection

The deployment and test checkpoint is `weights/best.pt`, selected on the
validation set. The best validation mAP50-95 was reached at epoch 95.

| Checkpoint | SHA-256 |
|---|---|
| `weights/best.pt` | `8fa3bdc31be6853cbebb18254b4a7996e6352435b372c83e95bafbef9c45d351` |
| `weights/last.pt` | `cea2a0d212c2cbdddd9bf34fa5edd48c4c2a222bd4e407ff03c1598e48f6efae` |

`last.pt` must not be substituted for `best.pt` when exporting or evaluating
this baseline.

## Held-out test results

The held-out test evaluation used 814 images and 2,176 ground-truth instances.

| Scope | Precision | Recall | mAP50 | mAP50-95 |
|---|---:|---:|---:|---:|
| Overall | 0.742 | 0.568 | 0.619 | 0.401 |
| Person | 0.907 | 0.861 | 0.899 | 0.710 |
| Helmet | 0.755 | 0.582 | 0.634 | 0.387 |
| Safety vest | 0.592 | 0.556 | 0.544 | 0.328 |
| Gloves | 0.680 | 0.362 | 0.447 | 0.266 |
| Shoes | 0.774 | 0.478 | 0.570 | 0.316 |

Test throughput on the Tesla T4 was 1.6 ms preprocessing, 3.1 ms inference,
and 1.5 ms postprocessing per image. These GPU timings must not be compared
directly with Android latency.

## Interpretation and limitations

- Person detection is substantially stronger than the PPE classes.
- Safety vest is limited by its small sample count: 530 annotations and only 22
  test images. This motivates the planned augmented-dataset experiment.
- Gloves has the lowest recall and mAP50-95; mobile tests also showed persistent
  false positives.
- SH17 `shoes` denotes generic footwear, not certified safety footwear. A shoes
  detection therefore cannot be interpreted as safety compliance.
- Training largely plateaus near the end; `best.pt`, not the last epoch, is the
  reproducible baseline.
- Future thresholds and model choices must be selected on validation data. The
  test set remains held out for final comparisons.

## Primary artifacts

- `experiments/sh17_yolo11n_baseline_v2_fastio/results.csv` and `results.png`: learning curves
- `sh17_yolo11n_baseline_v2_fastio/weights/best.pt`: selected checkpoint
- `sh17_yolo11n_baseline_v2_fastio/test_complete.json`: test summary
- `sh17_yolo11n_baseline_v2_fastio/test/`: test curves, matrices and predictions
- `sh17_yolo11n_baseline_v2_fastio/metadata/`: manifests and fingerprints
- `models/android/yolo11n_sh17_baseline_best_fp32.tflite`: Android FP32 model
- `models/android/yolo11n_sh17_baseline_best_fp32.json`: deployment manifest

## Android deployment contract

- Artifact SHA-256: `2fb0b1b4b2f96b8a0be58d226857ac2bce35e748f6109b1f54f11feaef4a5f11`
- Source checkpoint SHA-256: `8fa3bdc31be6853cbebb18254b4a7996e6352435b372c83e95bafbef9c45d351`
- Precision: FP32
- Input: RGB float32 NCHW `[1, 3, 640, 640]`, normalized to `[0, 1]`
- Output: float32 `[1, 9, 8400]`
- Letterboxing: required
- Embedded NMS: no
