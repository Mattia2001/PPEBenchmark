# PPE Rigs Wearpack — person-aware variant

Source: <https://universe.roboflow.com/genius-rtnnb/ppe-rigs-wearpack-xy7rm>

Pinned experiment input: Roboflow dataset version **1**, exported as YOLOv8.
Declared licence: **CC BY 4.0**.

Status: **complete Colab pipeline ready; audit not yet executed**.

Candidate contribution: protective hand gloves and explicitly labelled safety
boots. This variant was selected because its ontology also contains `person`,
alongside `helmet`, `vest`, `goggles` and missing-PPE classes.

The executed source audit showed that the strict person-completeness policy
retains a large boot contribution but only a smaller glove contribution. This
experiment is therefore classified as a **safety-boots-primary ablation**, with
gloves retained as a secondary contribution. Source-admission thresholds are
50 glove annotations across at least 25 images and 100 safety-boot annotations
across at least 50 images; these are data sufficiency gates, not model KPI
targets.

Canonical policy:

- retain `person`, `helmet`, `vest`, `gloves` and `boots`;
- map them to `person`, `helmet`, `safety_vest`, `gloves` and `safety_boots`;
- treat the exported version 1 `data.yaml` as authoritative: it contains 14
  classes, including `earmuff`, `no_earmuff` and `no_shoes`;
- exclude the auxiliary `goggles` and `earmuff` classes and every `no_*`
  class, including `no_earmuff` and `no_shoes`;
- admit only images containing `gloves` and/or `boots` with at least one
  annotated `person` box;
- retain all compatible positive boxes in admitted images;
- resolve Roboflow augmentation lineage, exact and perceptual duplicates both
  inside the source and against frozen v2;
- convert valid YOLO polygon annotations deterministically to their enclosing
  bounding boxes, while retaining a strict failure for genuinely malformed rows;
- treat glove, boot and vest semantics as provisional until the deterministic
  audit grids have been inspected.

The executable pipeline is
`../../pipelines/colab_v3_ppe_rigs_wearpack_yolo26n.ipynb`. A Roboflow API key
is needed only for the first download and must be stored in the Colab secret
`ROBOFLOW_API_KEY`; it is never persisted by the notebook.
