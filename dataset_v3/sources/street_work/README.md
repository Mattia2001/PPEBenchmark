# Street Work

Status: **complete Colab pipeline ready for audit and conditional training**.

## Frozen source contract

- Roboflow workspace/project: `data-science-dsamm/street-work-0nofy`;
- version: `2`;
- export: YOLOv8;
- declared licence: CC BY 4.0;
- public Universe count observed during pipeline design: 873 images;
- intended contribution: `gloves`.

The first run reads `ROBOFLOW_API_KEY` from Colab Secrets and saves a
fingerprinted raw archive to Google Drive. Later runs restore the archive and
do not require another download.

## Ontology and admission policy

The canonical mapping retains `person`, `helmet` and `gloves`. The remaining
source classes (`head`, `mask`, `cone`, `goggles`, `coverall`,
`face_shield`, `no_glasses`, and `no_gloves`) are excluded explicitly.

Only images containing at least one glove annotation and at least one
annotated person are admitted. No boxes are synthesized. Both ordinary YOLO
boxes and segmentation-style polygon rows are parsed; polygons are converted
deterministically to enclosing boxes and reported.

Before GPU training the approved source must contain at least:

- 50 glove annotations;
- 25 glove-positive images;
- 5 glove-positive images in each of the source `val` and `test` splits.

Exact, perceptual and Roboflow-lineage duplicates are removed within the
source. Candidate matches against frozen v2 are excluded only from Street
Work, leaving the v2 reference immutable.

## Promotion rule

This is a glove-only ablation. On the frozen-v2 test contract:

- `gloves` mAP50-95 must improve and reach at least 0.38;
- `safety_boots`, `person`, `helmet` and `safety_vest` are preservation
  classes and may lose at most 0.015 mAP50-95 each;
- aggregate v3 floors remain enforced.

TFLite export is deliberately deferred. The final mobile YOLO26n checkpoint
will be selected directly between the frozen v2 model and this candidate.
