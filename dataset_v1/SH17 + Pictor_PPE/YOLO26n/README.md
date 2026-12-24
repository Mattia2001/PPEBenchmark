# YOLO26n — SH17 + Pictor-PPE

Controlled experiment using the same unified dataset contract, splits, input
size and evaluation protocol as the YOLO11n run.

`notebooks/colab_pipeline_sh17_pictor_yolo26n.ipynb` contains the complete
reproducible pipeline. On a new Colab runtime, execution can start from section
04 by restoring the verified unified dataset archive already stored on Google
Drive.

YOLO26 evaluation and Android export use the one-to-many head
(`end2end=False`). This preserves the raw `[1, 9, 8400]` output contract used by
the existing PPEMobilePlatform decoder. Training has not started yet.
