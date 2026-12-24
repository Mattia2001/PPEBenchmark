# Pre-v2 performance baseline

Frozen on **2026-08-06**. This document records the results available before
the dataset-v2 ontology, source selection and training decisions are made. The
tables below must not be overwritten: later corrections or additional
evaluations must be recorded in a dated addendum.

## Reference experiments

| Experiment | Training corpus | Architecture | Epochs | Reference checkpoint |
|---|---|---:|---:|---|
| `sh17_yolo11n_baseline_v2_fastio` | SH17 | YOLO11n | 100 | `best.pt` |
| `sh17_pictor_yolo11n_v1_fastio` | SH17 + Pictor-PPE | YOLO11n | 100 | `best.pt` |
| `sh17_pictor_yolo26n_v1_fastio` | SH17 + Pictor-PPE | YOLO26n | 100 | `best.pt` (best validation epoch: 73) |

All models use the legacy five-class ontology: `person`, `helmet`,
`safety_vest`, `gloves`, `shoes`. In this ontology, `shoes` means generic
footwear and **not** certified safety footwear.

## Aggregate test performance

The SH17-only model is evaluated on the SH17 test set. The two unified models
are evaluated on the combined SH17 + Pictor-PPE test set.

| Model | Test images | Test annotations | Precision | Recall | mAP50 | mAP50-95 |
|---|---:|---:|---:|---:|---:|---:|
| YOLO11n, SH17 only | 814 | 2,176 | 0.742 | 0.568 | 0.619 | 0.401 |
| YOLO11n, SH17 + Pictor-PPE | 966 | 2,902* | 0.745 | 0.545 | 0.602 | 0.381 |
| **YOLO26n, SH17 + Pictor-PPE** | **966** | **2,902*** | **0.781** | **0.555** | **0.634** | **0.402** |

\* The persisted manifest contains 2,902 annotations. During evaluation,
Ultralytics removes one duplicated Pictor-PPE label, so 2,901 annotations are
effectively scored.

## Per-class mAP50-95

| Model and evaluation set | person | helmet | safety_vest | gloves | shoes |
|---|---:|---:|---:|---:|---:|
| YOLO11n SH17 baseline — SH17 test | 0.710 | 0.387 | 0.328 | 0.266 | 0.316 |
| YOLO11n unified — aggregate test | 0.683 | 0.378 | 0.269 | 0.273 | 0.304 |
| **YOLO26n unified — aggregate test** | **0.686** | **0.392** | **0.322** | **0.291** | **0.318** |
| YOLO11n unified — SH17 test | 0.721 | 0.406 | 0.293 | 0.282 | 0.313 |
| **YOLO26n unified — SH17 test** | **0.720** | **0.426** | **0.362** | **0.293** | **0.323** |
| YOLO11n unified — Pictor-PPE test | 0.558 | 0.374 | 0.155 | N/A | N/A |
| YOLO26n unified — Pictor-PPE test | 0.576 | 0.390 | 0.045 | N/A | N/A |

## YOLO26n improvement over unified YOLO11n

On the aggregate test set, YOLO26n improved precision by **+0.036**, recall by
**+0.010**, mAP50 by **+0.032** and mAP50-95 by **+0.021**. Its per-class
mAP50-95 changes were:

| person | helmet | safety_vest | gloves | shoes |
|---:|---:|---:|---:|---:|
| +0.003 | +0.015 | +0.054 | +0.018 | +0.014 |

The strongest relevant gain appears on `safety_vest`, but that class remains
the main weakness together with `gloves`.

## Interpretation constraints

- These are single-run point estimates; repeated seeds and confidence
  intervals are not yet available.
- Precision and recall depend on the selected confidence threshold. mAP is the
  more stable metric for comparing checkpoints because it integrates over
  confidence thresholds.
- Pictor-PPE has no `gloves` or `shoes` annotations and its test set contains
  only seven `safety_vest` instances in four images. The Pictor vest result is
  therefore highly unstable and must not drive model selection by itself.
- The aggregate legacy test contains generic `shoes`. It cannot measure the
  future `safety_boots` class.
- Ultralytics COCO reference metrics are useful architectural context but are
  not directly comparable with this PPE corpus.
- Dataset-v2 comparisons must preserve a frozen common-class benchmark for
  `person`, `helmet`, `safety_vest` and `gloves`, and use a separate v2 test set
  for the newly defined `safety_boots` class.

## Baseline conclusion

The current model to beat is **YOLO26n trained on SH17 + Pictor-PPE**. Its
aggregate reference is **0.634 mAP50 / 0.402 mAP50-95**, with
`safety_vest = 0.322` and `gloves = 0.291` mAP50-95. Dataset v2 should improve
these two minority classes without materially degrading `person` and
`helmet`.
