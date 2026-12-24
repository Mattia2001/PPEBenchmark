# YOLO11n — SH17 + Pictor-PPE

This directory contains the canonical pipeline and Android export for the
YOLO11n model trained from scratch on the unified SH17 + Pictor-PPE dataset.

## Contents

- `notebooks/`: dataset audit, annotation inspection, conversion, merge,
  training, evaluation and TFLite export notebooks;
- `models/android/`: the FP32 TFLite model and its tensor/deployment contract;
- `experiments/`: reserved for locally downloaded training and evaluation
  artifacts. The persistent source of truth remains Google Drive until all
  comparison cells have been completed and downloaded.

The unified dataset contains 8,873 images and 26,794 annotations over the five
canonical classes: person, helmet, safety vest, gloves and shoes. The completed
YOLO11n run used 100 epochs at 640 px and was initialized from `yolo11n.pt`.

The currently exported Android artifact is
`models/android/yolo11n_sh17_pictor_v1_best_fp32.tflite`.
