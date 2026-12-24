# Construction-PPE: audit, dataset v2 and YOLO26n results

Status: **accepted, merged, trained, evaluated and exported**.

This document freezes the first completed dataset-v2 experiment. The corpus
combines the legacy SH17 + Pictor-PPE data with Construction-PPE under the
canonical ontology:

1. `person`;
2. `helmet`;
3. `safety_vest`;
4. `gloves`;
5. `safety_boots`.

Generic SH17 `shoes` annotations are removed and are never interpreted as
`safety_boots`. Missing-PPE classes, `none` and `goggles` from
Construction-PPE are excluded rather than merged with positive PPE classes.

## Reproducible notebook sequence

1. [`00_download_inventory_construction_ppe - Copia.ipynb`](notebooks/00_download_inventory_construction_ppe%20-%20Copia.ipynb)
   downloads, fingerprints and inventories the official source;
2. [`01_audit_construction_ppe.ipynb`](notebooks/01_audit_construction_ppe.ipynb)
   audits semantics, boxes, leakage, duplicates and visual samples;
3. [`02_prepare_construction_ppe_v2.ipynb`](notebooks/02_prepare_construction_ppe_v2.ipynb)
   creates the cleaned canonical 640-pixel source;
4. [`03_restore_sh17_pictor_v2.ipynb`](notebooks/03_restore_sh17_pictor_v2.ipynb)
   restores the verified legacy archive and removes generic `shoes` labels;
5. [`04_merge_v2_sources.ipynb`](notebooks/04_merge_v2_sources.ipynb)
   audits cross-source overlap and freezes the unified corpus;
6. [`05_train_yolo26n_v2.ipynb`](notebooks/05_train_yolo26n_v2.ipynb)
   trains YOLO26n from COCO-pretrained weights and performs aggregate and
   source-aware held-out evaluation;
7. [`06_export_yolo26n_v2_android.ipynb`](notebooks/06_export_yolo26n_v2_android.ipynb)
   exports and verifies the best checkpoint as an FP32 LiteRT/TFLite model.

## Construction-PPE audit result

The source contains 1,416 valid images. Ten orphan label files, one duplicate
box and 14 lower-priority near-duplicate images crossing the official splits
are excluded. The canonical prepared source contains:

| Class | Annotations | Images |
|---|---:|---:|
| `person` | 2,231 | 1,326 |
| `helmet` | 1,720 | 1,033 |
| `safety_vest` | 1,604 | 1,034 |
| `gloves` | 1,419 | 692 |
| `safety_boots` | 1,571 | 656 |
| **Total** | **8,545** | **1,402 source images** |

The retained source split is 1,120 train, 141 validation and 141 test images.
Four train images remain intentional canonical negatives. No synthetic
`person` or PPE boxes are introduced.

Prepared-source archive:

```text
construction_ppe_v2_640_v1.tar.gz
SHA-256: 12296cac836690717f26c8690cfd11b944e5538156f9a5e2ef35c7e76c2c92c6
```

## Unified corpus growth over the transformed legacy source

The transformed legacy source is SH17 + Pictor-PPE after removing generic
SH17 `shoes`. One re-encoded cross-source duplicate is retained from
Construction-PPE and removed from the legacy side during the merge.

| Class | Legacy annotations | Unified v2 annotations | Absolute gain | Relative gain |
|---|---:|---:|---:|---:|
| `person` | 16,299 | 18,529 | +2,230 | +13.7% |
| `helmet` | 2,572 | 4,292 | +1,720 | +66.9% |
| `safety_vest` | 572 | 2,175 | +1,603 | +280.2% |
| `gloves` | 2,790 | 4,209 | +1,419 | +50.9% |
| `safety_boots` | 0 | 1,571 | +1,571 | new class |

The complete corpus grows from 8,873 images and 22,233 annotations to 10,274
images and 30,776 annotations. Its frozen archive is:

```text
sh17_pictor_construction_v2_640_v1.tar.gz
SHA-256: 10988e8c19b9650d2b8c8b81dcceb941911adae6f3d2cf982c37f2f8cd6656aa
```

## Controlled YOLO26n experiment

Experiment: `sh17_pictor_construction_v2_yolo26n_v1_fastio`.

- official COCO-pretrained `yolo26n.pt` initialization;
- 100 epochs, 640-pixel input, batch 16 and seed 42;
- Ultralytics 8.4.112;
- NVIDIA L4 runtime;
- 2.154 training hours and approximately 3.96 Colab compute units;
- model selection on validation data only;
- final evaluation with `weights/best.pt` on held-out test sets.

At the end of training, validation over 1,879 images and 5,302 instances
reported precision 0.810, recall 0.623, mAP50 0.691 and mAP50-95 0.434. The
separate held-out aggregate evaluation is the result used below.

## Held-out aggregate performance

The aggregate test contains 1,107 images and 3,446 annotations.

| Metric | Observed | Frozen success threshold | Delta | Result |
|---|---:|---:|---:|---|
| Precision | 0.850 | 0.780 | +0.070 | met |
| Recall | 0.698 | 0.620 | +0.078 | met |
| mAP50 | 0.762 | 0.680 | +0.082 | met |
| mAP50-95 | 0.466 | 0.440 | +0.026 | met |

Precision, recall and mAP50 also exceed their pre-registered stretch targets
of 0.82, 0.68 and 0.72. The 0.48 mAP50-95 stretch target is not yet reached.

### Per-class held-out mAP50-95

| Class | Test instances | Observed | Target | Delta | Result |
|---|---:|---:|---:|---:|---|
| `person` | 2,011 | 0.655 | 0.700 | -0.045 | not met |
| `helmet` | 567 | 0.431 | 0.450 | -0.019 | not met |
| `safety_vest` | 230 | 0.526 | 0.400 | +0.126 | met |
| `gloves` | 427 | 0.331 | 0.350 | -0.019 | not met |
| `safety_boots` | 211 | 0.387 | 0.350 provisional | +0.037 | met |

The largest intended improvement is obtained for `safety_vest`, which also
exceeds its 0.48 stretch target. `safety_boots` establishes a valid first
baseline. `gloves` improves but remains the weakest mature class relative to
its frozen target.

## Like-for-like comparison on the frozen legacy domain

The following is the strict comparison for the four shared classes. Both
models are evaluated on the same legacy images; generic `shoes` and the new
`safety_boots` class are excluded from this table.

| Class | Legacy YOLO26n | v2 YOLO26n | Absolute delta |
|---|---:|---:|---:|
| `person` | 0.686 | 0.680 | -0.006 |
| `helmet` | 0.392 | 0.389 | -0.004 |
| `safety_vest` | 0.322 | 0.338 | +0.016 |
| `gloves` | 0.291 | 0.294 | +0.002 |

The small `person` and `helmet` changes are not material regressions, while
both priority minority classes improve on the unchanged legacy domain. The
much stronger aggregate `safety_vest` result additionally shows that the new
Construction-PPE test domain is substantially better represented than in the
legacy corpus.

For context only, the old aggregate test reported precision 0.781, recall
0.555, mAP50 0.634 and mAP50-95 0.402. The new aggregate results are higher by
0.069, 0.143, 0.128 and 0.064 respectively. These deltas are descriptive, not
a strict causal comparison, because the aggregate test composition and fifth
class changed from generic `shoes` to `safety_boots`.

## Interpretation and current conclusion

- All four frozen aggregate success thresholds are met in one controlled run.
- The v2 corpus corrects the severe `safety_vest` imbalance and introduces a
  semantically distinct `safety_boots` class.
- `person` and `helmet` remain stable on the comparable legacy contract.
- `gloves`, `person` and `helmet` remain below their aggregate per-class
  targets and justify further source ablations and field evaluation.
- Results are single-run point estimates; repeated seeds and confidence
  intervals have not yet been measured.
- The official source declares an AGPL-3.0 licence. Licence implications for
  model and application redistribution must remain documented separately.

This checkpoint is the **first successful ontology-v2 reference model** and
is the baseline against which later Hugging Face and CHV ablations must be
accepted or rejected.
