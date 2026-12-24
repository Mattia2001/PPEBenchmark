# PPEBenchmark

Experimental computer-vision workspace for the master's thesis **Adaptive Task
Offloading for Mobile PPE Detection over 5G Networks**.

The repository is organized first by dataset configuration and then by model
architecture. Each model directory owns its notebooks, experiment artifacts and
deployment exports, so results from different datasets or architectures remain
independent and reproducible.

## Repository layout

```text
PPEBenchmark/
|-- dataset_v1/
|   |-- SH17 baseline/
|   `-- YOLO11n/
|       |-- notebooks/       # Complete SH17 Colab pipeline
|       |-- configs/         # Class and dataset mappings
|       |-- scripts/         # Standalone Python utilities
|       |-- experiments/     # Completed run and preserved historical runs
|       `-- models/android/  # FP32 TFLite deployment artifacts
|   |-- SH17 + Pictor_PPE/
|   |-- YOLO11n/
|   |   |-- notebooks/       # Audit, preparation, merge, train and export
|   |   `-- models/android/  # FP32 TFLite deployment artifacts
|   `-- YOLO26n/             # Completed controlled architecture experiment
|-- dataset_v2/              # Expanded, harmonized training corpus
|-- dataset_v3/              # Later dataset-pipeline experiments
|-- final_adjustments/       # Model export and quantization experiments
`-- research_software/       # Simulator, replay, and field-analysis source
```

## Reproducibility policy

- Dataset archives and generated image trees are not committed.
- Large training checkpoints (`.pt`) remain local or in persistent experiment
  storage such as Google Drive.
- Final TFLite deployment models and their JSON contracts are versionable.
- Historical interrupted runs are retained under `experiments/archive` and are
  not confused with the completed reference run.
- Kaggle credentials are always ignored.
- `research_software/` contains source and workflow notes only; field videos,
  annotations, acquisition ZIPs, training runs, and notebook outputs stay out
  of Git. See its README for the original workspace layout.

The current reference results are documented in the README/report stored inside
each model directory.
