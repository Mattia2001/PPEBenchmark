# Complete Colab pipelines

This directory contains self-contained Colab pipelines for dataset-v3
experiments. Each notebook restores the frozen v2 archive from Google Drive,
audits and prepares one candidate source, merges it, trains YOLO26n and runs
source-aware evaluation.

Available now:

- `colab_v3_construction_safety_yolo26n.ipynb`: complete, resumable pipeline
  for the first candidate source. It audits and pins the Hugging Face source,
  retains only target-positive images, resolves within-source and cross-source
  duplicates, merges with frozen v2, trains YOLO26n and evaluates promotion
  gates against the frozen v2 test contract.
- `colab_v3_ppe_rigs_wearpack_yolo26n.ipynb`: complete, resumable pipeline
  for Roboflow Universe project `genius-rtnnb/ppe-rigs-wearpack-xy7rm`,
  version 1. The first run reads `ROBOFLOW_API_KEY` from Colab Secrets and
  freezes a fingerprinted raw archive on Drive; later runs restore that
  archive without using the key. The audit maps only positive canonical
  classes, excludes `goggles` and every `no_*` class, and admits target-positive
  images only when `person` is also annotated.
- `colab_v3_street_work_yolo26n.ipynb`: complete, resumable final v3 source
  pipeline for Roboflow Universe project
  `data-science-dsamm/street-work-0nofy`, version 2. It treats Street Work as
  a glove-only ablation, excludes every incompatible or negative class,
  requires annotated `person` coverage, and stops before training if global
  or held-out glove support is insufficient.

No broad-union experiment is currently planned. After Street Work, model
selection is a direct comparison between the frozen v2 reference and the
final v3 candidate.

TFLite export is deliberately deferred until a final mobile model is selected.
