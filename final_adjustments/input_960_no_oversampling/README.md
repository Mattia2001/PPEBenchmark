# YOLO26n 960 on frozen v2, without oversampling

## Purpose

This experiment isolates the effect of increasing the YOLO26n input from 640
to 960 pixels. No sampling policy, ontology, split assignment, label, optimizer
or epoch count is intentionally changed.

The reference is the frozen v2 corpus composed of SH17, Pictor-PPE and
Construction-PPE:

- 10,274 unique images;
- 30,776 annotations;
- 7,288 train, 1,879 validation and 1,107 test images;
- classes: `person`, `helmet`, `safety_vest`, `gloves`, `safety_boots`.

## Important resolution policy

The frozen v2 archive contains images already reduced to a maximum side of 640
pixels. Upscaling those files to 960 would not restore any object detail and
would make the experiment misleading.

The pipeline therefore uses the frozen archive only as the authoritative
manifest, label and split contract. It downloads the three original sources
and re-materializes exactly the same accepted images at a maximum side of 960
pixels. The resulting archive is fingerprinted and persisted to Google Drive.

No box is added, removed or modified and no image is oversampled.

## Execution

Notebook:
[`colab_yolo26n_960_v2.ipynb`](colab_yolo26n_960_v2.ipynb)

Recommended workflow:

1. Run cells 1–7 on a CPU runtime. Kaggle credentials are required for SH17
   and Pictor-PPE. This creates and archives the verified true-960 corpus.
2. Switch to an L4 runtime. Runtime-local files are lost during the switch.
3. Rerun cells 1–4. The true-960 archive is restored from Drive, so the raw
   sources are not downloaded again.
4. Continue from the GPU-stage heading through training and evaluation.

The persisted dataset is expected at:

`/content/drive/MyDrive/PPEBenchmark/final_adjustments/datasets/sh17_pictor_construction_v2_960_v1.tar.gz`

The experiment output is expected at:

`/content/drive/MyDrive/PPEBenchmark/experiments/sh17_pictor_construction_v2_yolo26n_960_v1_fastio`

## Frozen controls

- model: `yolo26n.pt`;
- Ultralytics: 8.4.112;
- epochs: 100;
- patience: 25;
- batch: 16;
- input: 960;
- optimizer: `auto`;
- AMP: enabled;
- seed: 42;
- deterministic mode: enabled;
- disk cache: enabled;
- glove oversampling: disabled.

Compared with 640, a square 960 input contains 2.25 times as many pixels. The
expected costs are higher training time, GPU memory, mobile latency, energy and
thermal load. The accuracy gate has passed and the notebook now includes an
FP32 LiteRT/TFLite export. Export is not equivalent to promotion: acceptance
still requires a measured on-device end-to-end latency test.

The Android artifact uses:

- input tensor: `[1, 3, 960, 960]`, FP32, NCHW;
- raw output tensor: `[1, 9, 18900]`, FP32;
- one-to-many prediction head;
- no embedded NMS;
- no oversampling;
- mobile near-real-time rejection threshold: sustained end-to-end latency
  above 200 ms.

Artifacts are persisted under:

`/content/drive/MyDrive/PPEBenchmark/models/android`

with stem:

`yolo26n_sh17_pictor_construction_v2_960_best_fp32`

The export can be run on CPU. On a fresh Colab runtime, execute the dependency
installation cell in section 1 and then sections 19-23. These cells restore
the completed checkpoint, evaluation, protocol and promotion report directly
from Drive; rebuilding the dataset and rerunning training are unnecessary.

## Frozen accuracy reference

| Metric | v2 reference |
|---|---:|
| Precision | 0.850233 |
| Recall | 0.697558 |
| mAP50 | 0.761983 |
| mAP50-95 | 0.465851 |

Per-class mAP50-95 reference:

| Class | v2 reference |
|---|---:|
| person | 0.654613 |
| helmet | 0.430808 |
| safety_vest | 0.525664 |
| gloves | 0.331322 |
| safety_boots | 0.386846 |

## Completed accuracy result

| Metric | 640 reference | 960 candidate | Delta |
|---|---:|---:|---:|
| Precision | 0.850233 | 0.862672 | +0.012439 |
| Recall | 0.697558 | 0.724169 | +0.026611 |
| mAP50 | 0.761983 | 0.798944 | +0.036961 |
| mAP50-95 | 0.465851 | 0.494422 | +0.028571 |

| Class | 640 mAP50-95 | 960 mAP50-95 | Delta |
|---|---:|---:|---:|
| person | 0.654613 | 0.671464 | +0.016851 |
| helmet | 0.430808 | 0.490715 | +0.059907 |
| safety_vest | 0.525664 | 0.541713 | +0.016049 |
| gloves | 0.331322 | 0.376033 | +0.044711 |
| safety_boots | 0.386846 | 0.392187 | +0.005341 |

Accuracy promotion: **PASS**. Mobile promotion: **PENDING**.

The test membership and annotations remain frozen, but the 960 corpus uses
source pixels rather than the old 640 derivatives. The comparison therefore
measures the complete resolution treatment and is not a byte-identical image
comparison.
