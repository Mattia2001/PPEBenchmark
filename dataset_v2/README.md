# Public PPE dataset v2

This area contains the controlled evolution of the public PPE training corpus.
The completed SH17 and SH17 + Pictor-PPE experiments remain immutable reference
baselines; they are inputs to the comparison, not material to reorganize here.
The exact pre-v2 results are frozen in [LEGACY_BASELINE.md](LEGACY_BASELINE.md).
The canonical classes and annotation rules are frozen in
[ONTOLOGY_V2.md](ONTOLOGY_V2.md).

## Objective

Build a reproducible public-data corpus that improves the under-represented
`safety_vest` and `gloves` classes and resolves the semantic ambiguity between
generic shoes and actual safety footwear.

The frozen v2 ontology is:

1. `person`
2. `helmet`
3. `safety_vest`
4. `gloves`
5. `safety_boots`

Generic SH17 `shoes` annotations are excluded and must not be mapped to
`safety_boots`. See [ONTOLOGY_V2.md](ONTOLOGY_V2.md) for the complete source
mapping, worn-PPE and one-object-per-box policies.

## Layout

```text
dataset_v2/
|-- sources/                 # One independent audit workspace per source
|   |-- construction_ppe/
|   |-- ppe_detection_huggingface/
|   |-- chv/
|   `-- secondary_candidates/
|-- unified/                 # Approved mappings, manifests and merge notebooks
`-- models/                  # Experiments created only after the corpus is frozen
```

## Stage gates

A source may enter `unified/` only after documenting:

- origin, version, licence and citation;
- image and annotation counts;
- source-to-canonical class mapping;
- invalid, missing and duplicate annotations;
- annotation completeness for every canonical class;
- exact and perceptual duplicates against SH17, Pictor-PPE and accepted v2
  sources;
- split leakage checks and visual samples;
- an explicit include, include-partially or exclude decision.

Raw datasets, generated image trees and credentials are never committed. Audit
notebooks, small manifests, summaries and reproducibility metadata are
versioned.

## KPI target contract v1

Frozen on **2026-08-06**, before auditing or training on the new v2 sources.
These thresholds define success for the v2 phase; they are not guaranteed
outcomes. They must not be silently relaxed after observing the results. Any
revision requires a new dated contract and an explanation.

### Offline aggregate targets

The current reference is the unified YOLO26n model documented in
[LEGACY_BASELINE.md](LEGACY_BASELINE.md).

| Metric | Current reference | v2 success threshold | Stretch target |
|---|---:|---:|---:|
| Precision | 0.781 | >= 0.78 | >= 0.82 |
| Recall | 0.555 | >= 0.62 | >= 0.68 |
| mAP50 | 0.634 | >= 0.68 | >= 0.72 |
| mAP50-95 | 0.402 | >= 0.44 | >= 0.48 |

### Per-class mAP50-95 targets

| Canonical class | Current reference | v2 success threshold | Stretch target |
|---|---:|---:|---:|
| `person` | 0.686 | >= 0.70, with no material regression | >= 0.73 |
| `helmet` | 0.392 | >= 0.45 | >= 0.50 |
| `safety_vest` | 0.322 | >= 0.40 | >= 0.48 |
| `gloves` | 0.291 | >= 0.35 | >= 0.42 |
| `safety_boots` | No valid baseline | Establish after source audit | >= 0.35 provisionally |

For `safety_boots`, the success threshold will be frozen only if the audits
confirm a semantically valid class and a sufficiently representative held-out
test set. Generic footwear must not be used to make that target easier.

### Deployment operating-point targets

mAP alone does not define a useful safety-monitoring system. After selecting a
confidence threshold on validation data, the intended operating point is:

| Class | Precision target | Recall target |
|---|---:|---:|
| `person` | Reported, not optimized in isolation | >= 0.90 |
| `helmet` | >= 0.75 | >= 0.70 |
| `safety_vest` | >= 0.75 | >= 0.60 |
| `gloves` | >= 0.70 | >= 0.55 |
| `safety_boots` | To freeze after audit | To freeze after audit |

Recall is emphasized for PPE compliance because missed equipment is generally
more damaging than an additional candidate detection, while minimum precision
prevents an unusable false-alarm rate.

### Test-set and field requirements

- Aim for at least **150–200 ground-truth instances per target PPE class** in
  the frozen v2 test set; report uncertainty explicitly if this is impossible.
- Keep source-aware results in addition to aggregate metrics, so a large source
  cannot hide regressions on another domain.
- Evaluate the common legacy classes (`person`, `helmet`, `safety_vest`,
  `gloves`) on a frozen legacy benchmark as well as on the v2 test set.
- On the target phone, aim for median end-to-end local latency **<= 180 ms**,
  p95 **<= 220 ms** and sustained throughput **>= 5 FPS**.
- In the controlled 3–5 m field protocol, aim to detect the required PPE in at
  least **85% of valid frames**, with a **90% stretch target**.
- During a 10-minute run, aim to keep latency degradation below **20%** and
  report temperature, battery use and dropped/processed frames.

## Model-selection rule

A model is not promoted solely because its aggregate mAP is higher. Promotion
requires:

1. improvement in the priority classes `safety_vest` and `gloves`;
2. no material regression on `person` and `helmet`;
3. acceptable class-wise precision/recall at a declared confidence threshold;
4. source-aware and field-test evidence;
5. mobile latency and stability compatible with the application, or a clear
   role as a remote-inference model.
