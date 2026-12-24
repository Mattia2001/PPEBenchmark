# Dataset v3: targeted gloves and safety-boots improvement

Frozen on **2026-08-10** before auditing any v3 source or training a v3 model.

Dataset v3 is a focused continuation of the public-data PPE benchmark. It does
not restart the corpus from zero: every experiment restores the verified
SH17 + Pictor-PPE + Construction-PPE v2 archive from Google Drive and adds only
sources that can improve the two remaining tail classes:

- `gloves`;
- `safety_boots`.

The canonical five-class ontology remains unchanged:

1. `person`;
2. `helmet`;
3. `safety_vest`;
4. `gloves`;
5. `safety_boots`.

Candidate selection and model promotion are driven exclusively by `gloves`
and `safety_boots`. Compatible `person`, `helmet` and `safety_vest`
annotations may nevertheless be retained when they are needed to keep each
training image semantically complete. Removing valid boxes while leaving the
objects visible would incorrectly teach the detector that they are
background. Such retained labels are a consistency safeguard, not a v3
optimization objective, and their contribution must be reported separately.

The exact v2 reference metrics and checkpoint contract are recorded in
[BASELINE_V2.md](BASELINE_V2.md).

## Workflow

Unlike dataset v2, the normal unit of execution is now one complete Colab
pipeline per candidate source. Each pipeline should:

1. mount Google Drive and restore the verified v2 archive;
2. download and fingerprint the candidate dataset at a pinned version;
3. inventory images, annotations, classes, splits and licence metadata;
4. audit glove and footwear semantics with deterministic visual samples;
5. remove invalid annotations, unwanted classes and unreliable negatives;
6. detect exact, perceptual and lineage duplicates within the source and
   against the frozen v2 corpus;
7. materialize a canonical source centered on `gloves` and/or `safety_boots`,
   while preserving other compatible boxes required to avoid false-negative
   background labels;
8. merge it with the immutable v2 corpus and create source-aware evaluation
   contracts;
9. train YOLO26n with the frozen v2 training configuration;
10. evaluate aggregate, frozen-v2 and candidate-source test contracts;
11. enforce the v3 promotion gates and persist all reproducibility metadata.

TFLite export is intentionally outside these source pipelines. Only the model
selected as the final mobile candidate will be exported and field-tested.

## Candidate order

| Priority | Source | Intended contribution | Status |
|---:|---|---|---|
| 1 | Construction Safety Object Detection | `gloves`, candidate `safety_boots` | audited; individual model rejected |
| 2 | PPE Rigs Wearpack person-aware v1 | `gloves`, explicit `safety_boots` | audited; individual model rejected |
| 3 | Street Work v2 | `gloves` final ablation | complete pipeline ready |

Sources are audited independently. A dataset is merged only when its target
annotations are semantically compatible, adequately complete and not merely a
duplicate or derivative of an accepted source.

## Annotation policy

### Gloves

Accept protective work gloves only when worn on the hands. Exclude medical,
cosmetic and sports gloves, bare hands, loose gloves and ambiguous objects.

### Safety boots

Accept footwear only when the source explicitly identifies it as protective
footwear and visual sampling supports that interpretation. The item must be
worn on the foot and be compatible with an industrial or construction safety
context. Exclude generic shoes, sneakers, dress shoes, sandals, flip-flops,
unworn footwear and ambiguous boxes.

The source label name alone is not sufficient evidence. Audit samples must be
stratified by split and normalized box area, with additional attention to
small and distant objects.

### Other classes

Missing-PPE classes such as `no_gloves` or `no_boots` and ontology-incompatible
classes remain excluded. Existing compatible `person`, `helmet` and
`safety_vest` boxes may be retained only when the audit finds their annotation
coverage sufficiently complete. Their counts and effects must remain visible
in source-aware reports. No person or PPE boxes are synthesized.

Images containing visible but unannotated canonical objects must not be
treated automatically as reliable negatives. A source with incomplete
non-target annotations requires an explicit safe policy, such as excluding
affected images or retaining only crops that do not create false background;
otherwise it is rejected. The decision must be documented by each source
audit.

## V3 KPI contract

The v2 baseline is already a credible research prototype. V3 is promoted only
if it produces a material tail-class improvement without sacrificing the
stable classes.

### Aggregate gates on the frozen v2 test contract

| Metric | Frozen v2 | V3 minimum | V3 stretch |
|---|---:|---:|---:|
| Precision | 0.850 | >= 0.83 | >= 0.86 |
| Recall | 0.698 | >= 0.69 | >= 0.72 |
| mAP50 | 0.762 | >= 0.75 | >= 0.78 |
| mAP50-95 | 0.466 | >= 0.46 | >= 0.49 |

These aggregate floors prevent a tail-class gain from hiding a broad model
regression. They are not the primary optimization objective.

### Per-class mAP50-95 gates

| Class | Frozen v2 | V3 success | V3 stretch | Regression rule |
|---|---:|---:|---:|---|
| `person` | 0.655 | preserve | >= 0.67 | drop <= 0.015 |
| `helmet` | 0.431 | preserve | >= 0.45 | drop <= 0.015 |
| `safety_vest` | 0.526 | preserve | >= 0.54 | drop <= 0.015 |
| `gloves` | 0.331 | >= 0.38 | >= 0.42 | must improve |
| `safety_boots` | 0.387 | >= 0.42 | >= 0.47 | must improve |

For a candidate to replace v2, both target classes should improve. A source
that improves only one class can still be retained for a later combined v3
experiment, but its model is not the final mobile candidate.

At a validation-selected operating point, the desired recall is at least 0.55
for `gloves` and 0.60 for `safety_boots`, while maintaining usable precision.
These operating-point metrics must be reported separately from mAP.

## Model-selection and stopping rule

The final v3 model is selected using source-aware and frozen-v2 evaluations,
not aggregate metrics alone. A model is promoted only when:

- the target-class gains satisfy the table above or provide comparably strong
  recall improvements;
- no stable class violates its regression limit;
- improvements are visible on both aggregate and relevant source-aware tests;
- qualitative predictions do not reveal generic-footwear contamination;
- a field test confirms useful temporal stability on the target phone.

After the Street Work audit, the data-expansion phase stops. No broad-union
experiment is currently planned: the definitive mobile YOLO26n is selected
between the frozen v2 reference and the Street Work candidate. This prevents
the CV work from displacing the thesis's primary adaptive-offloading research.

## Directory layout

```text
dataset_v3/
|-- BASELINE_V2.md
|-- README.md
|-- pipelines/                # Complete Colab pipelines, one per experiment
|-- sources/
|   |-- construction_safety_object_detection/
|   |-- ppe_rigs_wearpack_2/
|   `-- street_work/
|-- reports/                  # Small comparison tables and final decisions
`-- models/                   # Metadata for promoted checkpoints; no raw runs
```

Raw datasets, generated image trees, checkpoints, credentials and Colab run
directories are stored outside Git. Only notebooks, reports, small manifests,
hashes and reproducibility metadata belong in the repository.
