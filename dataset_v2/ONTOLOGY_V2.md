# PPE detection ontology v2

**Status:** frozen ontology contract v1  
**Frozen on:** 2026-08-07  
**Scope:** public datasets used for mobile and remote PPE object detection

This document records the semantic and annotation decisions made before the
dataset-v2 source audits and training experiments. Its purpose is to make all
source conversions reproducible and to prevent class meanings from changing
after results have been observed.

## Canonical classes

The class identifiers and names are fixed for dataset v2.

| ID | Canonical name | Operational meaning |
|---:|---|---|
| 0 | `person` | A visible person or worker, including a partially visible or occluded person when the source dataset considers the instance identifiable. |
| 1 | `helmet` | An industrial protective helmet worn on the head. |
| 2 | `safety_vest` | A high-visibility or reflective safety vest worn on the torso. |
| 3 | `gloves` | A protective work glove worn on a hand. |
| 4 | `safety_boots` | A protective work boot or safety shoe worn on a foot and labelled as such by the source dataset. |

The ontology deliberately uses `safety_vest` rather than generic `vest`, and
`safety_boots` rather than generic `shoes`.

## Source-grounded PPE semantics

Dataset v2 trusts the declared semantics of an accepted public source. If its
provider identifies an object as `safety_boots`, the conversion assumes that it
is protective footwear, or at least that its visual appearance is consistent
with footwear intended for an occupational environment. The same principle
applies to helmets, safety vests and protective gloves.

The resulting model performs visual recognition; it cannot verify regulatory
certification, material properties or the actual protection level of a PPE.
Claims in the thesis and software must therefore refer to visually identifiable
PPE according to the adopted datasets, not to certification of the equipment.

An exhaustive manual inspection of every source image is outside the project
scope. Each source audit will instead verify its documentation, class mapping,
annotation statistics, integrity and representative visual samples. Residual
annotation noise is accepted as a limitation and must be reported.

## Positive classes only

All absence or non-compliance classes are removed from the training ontology,
including names such as:

- `no_helmet` or `no-hardhat`;
- `no_vest` or `no-safety-vest`;
- `no_gloves`;
- `no_boots`;
- equivalent spelling variants.

PPE absence is not an object category. It is derived by detecting a person,
associating worn PPE with that person and comparing the observed set against
the PPE required by the experiment.

This decision is **person-specific**. In a frame containing two workers, one
helmet elsewhere in the frame does not make both workers compliant.

## Worn-PPE rule

The target behaviour is to detect a PPE only while it is worn over its expected
body region:

| PPE | Expected body region |
|---|---|
| `helmet` | head |
| `safety_vest` | torso |
| `gloves` | hands |
| `safety_boots` | feet |

A removed helmet held in a hand, a vest hanging in the scene or unused gloves
lying on a surface are outside the target semantics. Dataset-v1 field tests
already indicated this behaviour for the trained models. Dataset-v2 tests will
verify it explicitly because the detector alone cannot guarantee correct use
without suitable training annotations.

No separate classes such as `helmet_worn`, `helmet_not_worn` or
`incorrectly_worn` are introduced. Compliance and person-PPE association remain
downstream application logic.

## Annotation unit

One bounding box represents one physical object:

- one person: one box;
- one helmet: one box;
- one vest: one box;
- one glove: one box;
- one boot: one box.

Two gloves or two boots therefore require two annotations. Left and right are
not separate classes. Source annotations that enclose an entire pair in one box
must not be split automatically; the inconsistency must be identified during
the source audit and handled through an explicit include, partial-include or
exclude decision.

## Mapping and exclusions

### SH17 generic shoes

The SH17 `shoes` class is excluded from dataset v2 and must never be mapped to
`safety_boots`. Previous mobile tests showed that its model detects ordinary
footwear, including footwear unsuitable for industrial protection.

Using SH17 shoes as hard negatives could help separate ordinary footwear from
safety boots, but doing so safely would require a visual audit to ensure that
true protective footwear is not left unlabelled. This optional experiment is
deferred as future work because of the available time.

### Negative source classes

Annotations expressing missing PPE are discarded rather than remapped. Their
images may still be useful when valid positive annotations, such as `person`,
are complete and compatible with the canonical ontology.

### Auxiliary classes

Classes such as `head`, `face`, `hands`, `worker` compliance states and generic
clothing are not part of the model output. A source `worker` class may be mapped
to `person` only when its object and bounding-box semantics are compatible.
Original auxiliary annotations may be preserved in audit metadata but are not
included in canonical YOLO labels.

## Annotation completeness policy

Unlabelled PPE visible in an image can be learned as background and damage the
corresponding class. Exhaustively reviewing thousands of images is not feasible,
so dataset v2 adopts the following bounded policy:

1. trust the annotation scope declared by the source provider;
2. inspect representative random and class-stratified samples;
3. report which canonical classes each source claims to annotate;
4. quantify missing files, malformed boxes, class counts and empty labels;
5. record evident systematic omissions found in the sample audit;
6. exclude or partially include a source only when a material incompatibility
   is demonstrated.

The absence of an exhaustive audit is a documented threat to validity, not an
implicit claim that every annotation is complete.

## Small, distant and occluded objects

Small PPE is retained. Long-distance detection is one of the central challenges
of the thesis and must not be made artificially easier by removing small boxes.
For each ground-truth annotation, the dataset audit should calculate:

- bounding-box width and height in pixels;
- bounding-box pixel area;
- normalized width and height;
- normalized area, `box_area / image_area`;
- aspect ratio;
- whether the box touches an image boundary;
- where possible, PPE area relative to its associated person box.

Training and test reports should stratify performance by object area whenever
the number of samples permits it. Exact physical distance and true occlusion
cannot be recovered reliably from a two-dimensional bounding box and must not
be fabricated.

For live experiments, the following observable or derived features are useful
future inputs to the offloading decision:

| Feature | Interpretation |
|---|---|
| `boxWidthPx`, `boxHeightPx`, `boxAreaPx` | Effective detected-object resolution |
| `normalizedBoxArea` | Scale independent of camera-frame resolution |
| `relativeAreaToPerson` | PPE scale relative to its associated worker |
| `touchesFrameBoundary` | Proxy for truncation |
| `overlapCount` or maximum IoU | Proxy for scene crowding and possible occlusion |
| number of persons and detections | Scene complexity |
| detection confidence | Model uncertainty, not ground-truth visibility |
| frame brightness and contrast | Illumination conditions |
| blur score | Motion or focus degradation |

These fields should be treated as measurable proxies. A semantic
`visibilityPercentage` should only be stored when a dataset or controlled test
provides a defensible ground truth.

## Evaluation protocol

Dataset v2 will be evaluated through complementary evidence:

1. **Frozen legacy comparison:** evaluate the four shared classes `person`,
   `helmet`, `safety_vest` and `gloves` against the previous models.
2. **Native v2 benchmark:** evaluate all five canonical classes, including the
   newly introduced `safety_boots` class.
3. **Source-aware evaluation:** retain per-source results so aggregate metrics
   cannot hide a domain-specific regression.
4. **Mobile field evaluation:** collect videos and JSON/JSONL telemetry from
   controlled tests with worn PPE, motion and increasing distance.

The old SH17 `shoes` score is historical evidence only. It is not a baseline
for `safety_boots` because the two classes have different semantics.

The quantitative targets and the pre-v2 results are defined in
[README.md](README.md) and [LEGACY_BASELINE.md](LEGACY_BASELINE.md).

## Change control

This ontology is frozen before the source audits. If a dataset exposes a
semantic incompatibility that makes a rule impractical, the rule must not be
silently changed. A new ontology version must document:

- the previous rule;
- the proposed change;
- the affected sources and annotations;
- the impact on comparability with earlier experiments.
