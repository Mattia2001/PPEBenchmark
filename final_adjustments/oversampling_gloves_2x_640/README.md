# Experiment A: YOLO26n 640 with glove-aware 2x oversampling

## Objective

Test whether increasing the frequency of glove-positive training images can
improve the frozen-v2 YOLO26n mobile model without increasing its inference
resolution, parameter count or expected latency.

The experiment changes exactly one independent variable: the sampling
frequency of training images containing `gloves`.

## Frozen reference

- dataset: SH17 + Pictor-PPE + Construction-PPE v2;
- archive: `sh17_pictor_construction_v2_640_v1.tar.gz`;
- SHA-256: `10988e8c19b9650d2b8c8b81dcceb941911adae6f3d2cf982c37f2f8cd6656aa`;
- images: 10,274;
- annotations: 30,776;
- train/val/test images: 7,288 / 1,879 / 1,107;
- model: COCO-pretrained YOLO26n;
- input: 640x640;
- epochs: 100;
- seed: 42;
- Ultralytics: 8.4.112.

## Oversampling policy

Every training image containing at least one class-3 (`gloves`) annotation is
represented twice during an epoch:

1. its original exposure;
2. one additional exposure under a deterministic `oversample_gloves2x__*`
   filename.

An image is duplicated once regardless of whether it contains one or several
glove boxes. This is image-level 2x oversampling, not instance-level weighting.

Each duplicate preserves every original bounding box, including co-occurring
`person`, `helmet`, `safety_vest` and `safety_boots`. Consequently, the
notebook reports the exposure increase for all five classes rather than
claiming that only glove annotations are repeated.

The derived image tree is local and uses hard links when supported. It is
reconstructed from the verified v2 archive and is not persisted as another
large dataset archive.

## Leakage and evaluation safeguards

- oversampling is restricted to `train`;
- validation and test receive no duplicates;
- the 1,107-image aggregate test set is identical to frozen v2;
- legacy and Construction-PPE source-aware test contracts are unchanged;
- online augmentation remains the standard frozen YOLO26n training behavior;
- a manifest maps every duplicate to its source image and label.

Therefore, evaluation metrics remain directly comparable with the frozen-v2
reference. Training epochs contain more exposures and optimizer updates, which
is an intentional consequence and is recorded in the protocol metadata.

## Frozen-v2 reference metrics

### Aggregate

| Metric | Reference | Candidate floor |
|---|---:|---:|
| Precision | 0.850233 | 0.83 |
| Recall | 0.697558 | 0.69 |
| mAP50 | 0.761983 | 0.75 |
| mAP50-95 | 0.465851 | 0.46 |

### Per-class mAP50-95

| Class | Reference | Promotion rule |
|---|---:|---|
| `person` | 0.654613 | drop no greater than 0.015 |
| `helmet` | 0.430808 | drop no greater than 0.015 |
| `safety_vest` | 0.525664 | drop no greater than 0.015 |
| `gloves` | 0.331322 | must improve and reach at least 0.38 |
| `safety_boots` | 0.386846 | drop no greater than 0.015 |

The notebook reports glove precision, recall, mAP50 and mAP50-95 separately.
A numeric pass still requires qualitative inspection and a TFLite field test
on the target phone.

## Colab execution

Run
[colab_yolo26n_640_gloves2x.ipynb](colab_yolo26n_640_gloves2x.ipynb)
with a GPU runtime. An NVIDIA L4 is recommended for compute efficiency. The
notebook is resumable and stores checkpoints, metrics, manifests and protocol
metadata under `MyDrive/PPEBenchmark`.

TFLite export is intentionally deferred until this candidate has been compared
with frozen v2.
