# Frozen dataset-v2 reference for dataset v3

Frozen on **2026-08-10**. This file records the clean reference that every v3
experiment must restore and evaluate against. It must not be overwritten by
later results; corrections require a dated addendum.

## Reference corpus and model

| Item | Frozen value |
|---|---|
| Corpus | SH17 + Pictor-PPE + Construction-PPE, ontology v2 |
| Dataset archive | `sh17_pictor_construction_v2_640_v1.tar.gz` |
| Archive SHA-256 | `10988e8c19b9650d2b8c8b81dcceb941911adae6f3d2cf982c37f2f8cd6656aa` |
| Images | 10,274 |
| Annotations | 30,776 |
| Architecture | YOLO26n |
| Experiment | `sh17_pictor_construction_v2_yolo26n_v1_fastio` |
| Training | COCO-pretrained initialization, 100 epochs, 640 px, batch 16, seed 42 |
| Selected checkpoint | `weights/best.pt` |

The canonical classes are `person`, `helmet`, `safety_vest`, `gloves` and
`safety_boots`. Generic SH17 `shoes` annotations were removed and are not
treated as safety footwear.

## Frozen held-out performance

The source-aware evaluation used for v3 comparison contains 1,107 images and
3,446 annotations.

| Metric | Value |
|---|---:|
| Precision | 0.850233 |
| Recall | 0.697558 |
| mAP50 | 0.761983 |
| mAP50-95 | 0.465851 |

### Per-class mAP50-95

| Class | Test instances | mAP50-95 |
|---|---:|---:|
| `person` | 2,011 | 0.654613 |
| `helmet` | 567 | 0.430808 |
| `safety_vest` | 230 | 0.525664 |
| `gloves` | 427 | 0.331322 |
| `safety_boots` | 211 | 0.386846 |

## Why this is the v3 baseline

This experiment is preferred over the later Hugging Face ablations because it
uses human annotations with a complete canonical ontology and has the clearest
provenance and comparison contract. The Hugging Face source improved some
nominal aggregate metrics, but lacked human `person` annotations; adding
teacher-generated person boxes did not produce a decisive improvement over
the non-pseudo-labelled ablation.

Dataset v3 therefore begins from this clean, reproducible checkpoint and
targets only the remaining weaknesses: `gloves` and `safety_boots`.

## Reference implementation

The full audit, merge, training and export record is documented in
[`../dataset_v2/sources/construction_ppe/README.md`](../dataset_v2/sources/construction_ppe/README.md).
