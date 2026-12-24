# PPE Detection (Hugging Face) audit

Status: **audit started - primary candidate**.

The advertised classes `Vest`, `Gloves`, `Safety Shoe` and `Helmet` align well
with the v2 objectives. The audit must verify actual annotation quality,
provenance, licence, duplicate or augmented images, the meaning of `Safety
Shoe`, and whether visible persons are left unannotated.

No source class is accepted solely from the dataset card. The final mapping is
written only after visual and statistical inspection.

## Frozen source reference

- Hugging Face repository: `51ddhesh/PPE_Detection`;
- pinned archive revision: `a89c2390e549356e185c894c0d13f387e9503364`;
- archive SHA-256: `4b10c6da2abc0f9b5ddf0b37513879ae16922b9f3f21e8b75de12f45cd3de9ac`;
- archive size: `667690668` bytes;
- declared licence: CC BY 4.0.

The first reproducible audit step is
[`00_download_inventory_ppe_detection_hf.ipynb`](notebooks/00_download_inventory_ppe_detection_hf.ipynb).

The source does not advertise a `person` class. This is a stage-gate issue:
unannotated workers must not silently become negative background examples for
the canonical `person` class. The detailed audit must also establish whether
`Safety Shoe` is semantically compatible with `safety_boots` and investigate
the unresolved upstream provenance behind the stated Roboflow export.

## Notebook 00 observations

- 12,078 valid 640x640 images and no corrupted images;
- 8,774 train, 2,070 validation and 1,234 test images;
- 16,011 valid annotation rows and one malformed row;
- 3,756 empty label files (31.1% of all images);
- no missing or orphan image-label pairs;
- the dataset-card class order is incorrect.

The authoritative internal YAML defines `Gloves`, `Vest`, `goggles`, `helmet`,
`mask`, `safety_shoe` for IDs 0 through 5. Consequently, any conversion based
on the card order would silently corrupt almost every label. The detailed
stage-gate audit is implemented in
[`01_detailed_audit_ppe_detection_hf.ipynb`](notebooks/01_detailed_audit_ppe_detection_hf.ipynb).

## Detailed-audit decision

The source is admitted to a controlled training ablation, not promoted as a
clean ground-truth corpus. Notebook 01 found:

- 11,819 proposed canonical PPE boxes;
- 6,190 images with no retained canonical annotation;
- 1,137 exact duplicate pairs, including 512 cross-split pairs;
- 4,111 perceptual cross-split candidates;
- no `person` annotations despite visibly containing people.

The 6,190 unreliable canonical-negative images are excluded. Duplicate and
Roboflow-lineage components are reduced to one deterministic representative,
using `test > val > train` to avoid test leakage. No `person` box is
synthesized. The resulting model must be rejected if it materially regresses
on `person` over the frozen previous-v2 test contract.

Before observing the ablation result, material regression is frozen as a
decrease greater than **0.020 absolute mAP50-95** for `person` on that unchanged
test contract. Precision and recall deltas must also be reported; if either
falls by more than 0.030, promotion requires explicit field evidence rather
than aggregate-metric compensation from the new PPE classes.

The controlled preparation is implemented in
[`02_prepare_ppe_detection_hf_v2.ipynb`](notebooks/02_prepare_ppe_detection_hf_v2.ipynb).

Notebook 02 retains 3,599 positive, deduplicated images containing 7,458 PPE
annotations. The frozen previous-v2 dataset remains immutable; the next stage
restores both persistent archives, audits cross-source overlap and excludes
only conflicting Hugging Face variants before materializing the combined
dataset. This merge is implemented in
[`03_merge_previous_v2_with_ppe_detection_hf.ipynb`](notebooks/03_merge_previous_v2_with_ppe_detection_hf.ipynb).

The resulting expanded corpus contains 13,784 images and 38,017 annotations.
The controlled YOLO26n ablation, including a fresh evaluation of the previous
checkpoint and the mandatory `person` promotion gate, is implemented in
[`04_train_yolo26n_hf_ablation.ipynb`](notebooks/04_train_yolo26n_hf_ablation.ipynb).

## Semi-supervised person branch

The first direct-merge experiment showed useful gains for the target PPE
classes without a large `person` mAP regression, but the HF images still teach
the detector that visible, unlabelled people are background. A separate
semi-supervised branch starts immediately after notebook 02 in
[`03a_autolabel_person_yolo26x_hf.ipynb`](notebooks/03a_autolabel_person_yolo26x_hf.ipynb).

The COCO-pretrained YOLO26x teacher is calibrated against manually labelled
previous-v2 validation images before producing HF person candidates. Its
threshold must pass frozen precision, recall and F1 floors. Pseudo person boxes
are materialized only in HF train and validation labels; HF test remains
pseudo-label-free, and final person promotion continues to depend exclusively
on the unchanged human-labelled previous-v2 test contract. Teacher confidence,
box geometry and provenance remain available in separate manifests.
