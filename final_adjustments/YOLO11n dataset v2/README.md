# YOLO11n 640 on PPE dataset v2

## Objective

This experiment tests whether YOLO11n offers a better mobile speed-accuracy trade-off than the current YOLO26n 640 reference. It is an architecture-only comparison on the frozen ontology-v2 corpus built from SH17, Pictor-PPE and Construction-PPE.

The ontology is unchanged:

1. `person`
2. `helmet`
3. `safety_vest`
4. `gloves`
5. `safety_boots`

## Controlled protocol

- Frozen dataset archive: `sh17_pictor_construction_v2_640_v1.tar.gz`
- Expected archive SHA-256: `10988e8c19b9650d2b8c8b81dcceb941911adae6f3d2cf982c37f2f8cd6656aa`
- Train/validation/test membership and labels: unchanged
- Input: 640 x 640
- Training initialization: official COCO-pretrained `yolo11n.pt`
- Epochs: 100
- Patience: 25
- Batch: 16
- Seed: 42, deterministic mode
- Optimizer policy: Ultralytics `auto`
- Ultralytics: 8.4.112
- Oversampling: none
- Additional augmentation beyond the reference: none

The architecture is the only intended difference from the completed YOLO26n 640 v2 experiment.

## Frozen YOLO26n 640 v2 reference

Aggregate held-out test metrics:

| Metric | Reference |
|---|---:|
| Precision | 0.850233 |
| Recall | 0.697558 |
| mAP50 | 0.761983 |
| mAP50-95 | 0.465851 |

Per-class mAP50-95:

| Class | Reference |
|---|---:|
| person | 0.654613 |
| helmet | 0.430808 |
| safety_vest | 0.525664 |
| gloves | 0.331322 |
| safety_boots | 0.386846 |

## Screening and deployment decision

YOLO11n is retained for mobile testing only if its aggregate mAP50-95 falls by no more than 0.02, precision/recall/mAP50 remain within their declared tolerances, and no class loses more than 0.03 mAP50-95.

The completed YOLO11n experiment passed the accuracy screen. Aggregate results on the frozen test contract were precision 0.844785, recall 0.668930, mAP50 0.752135 and mAP50-95 0.457847. The largest per-class regression was observed for `gloves` (-0.024657 mAP50-95), while `safety_vest` improved by 0.008253.

Passing this screen is not deployment approval. Sections 16-20 of the notebook export `best.pt` to an FP32 LiteRT/TFLite model, verify the Android tensor contract `[1,3,640,640] -> [1,9,8400]`, run a CPU smoke test and persist the model, JSON metadata and ZIP package under `PPEBenchmark/models/android` in Google Drive. Existing Android artifacts are not overwritten.

The mobile decision compares YOLO11n 640 with YOLO26n 640 on the same smartphone and uses end-to-end frame-to-overlay latency, detection stability and thermal behavior. The near-real-time requirement is p95 latency at or below 200 ms, with a preferred median at or below 180 ms. CPU and Colab timings are not acceptance measurements.

## Notebook

Run `colab_yolo11n_640_v2.ipynb` on a Colab GPU for training. Interrupted training can resume from the persisted `last.pt`; final evaluation always uses `best.pt`. Because training and evaluation are already complete, the export sections can also be executed in a fresh CPU runtime after running the pinned dependency-installation cell; they restore the finished experiment directly from Google Drive and do not require the dataset.
