# Ground-truth video split v1

Frozen candidate split, 2026-11-04. The authoritative assignment and source
SHA-256 hashes are in `split_manifest_v1.csv`. Paths are relative to this
directory. Original MP4 files have not been moved, renamed or copied.

| Use | Videos | Duration | Share of recorded duration |
| --- | ---: | ---: | ---: |
| Train | 7 | 509 s | 58.2% |
| Validation | 2 | 114 s | 13.0% |
| Development (train + validation) | 9 | 623 s | 71.2% |
| Final test | 4 | 252 s | 28.8% |

This implements the agreed approximate 70/30 development/final-test split by
whole recordings, while also approaching 70/30 by duration. The two morning A
all-PPE out/return recordings remain together in final test. The two morning B
all-PPE out/return recordings remain together in train; the two afternoon A
all-PPE out/return recordings remain together in validation. The final test
contains all-PPE material from A and B, both morning and lower afternoon light,
and an afternoon no-gloves case. Artificial light is represented only in train.

## Use rules

1. Annotate selected frames in **all three splits**, including final test.
   "Untouchable" means final-test labels and model results must not be used to
   choose a policy, reward, thresholds, sample windows or hyperparameters.
2. Choose extraction settings and annotation rules using train, then validate
   them using validation. Do not inspect final-test predictions to revise them.
   Pure source-video visual quality control and reference annotation are
   permitted, but record any exclusion before final scoring.
3. Every derived frame and prediction retains `video_id`, original frame index,
   presentation timestamp, source SHA-256, and split. Do not random-split frames.
4. Names provide provisional scene, PPE and lighting metadata, **not verified
   reference labels**. Every row has `visual_qc=PENDING` until checked against
   the footage. Missing annotations never imply that PPE is absent.
5. All model alternatives must run on the same selected source frames under
   their declared preprocessing. Existing baseline JSONL measurements supply
   timing, failure and resource models, not frame-aligned ground truth.

## Limits

These recordings share a phone, operator and workplace; the split is not an
independent-site or independent-person test. Scene A appears in every split,
although paired trajectory recordings were kept together. There is only one
no-helmet and one no-vest recording; both are in train, so final-test claims for
those absence conditions are unsupported. The single artificial-light recording
is in train, with no independent artificial-light evaluation. Report these
limits rather than treating the percentages as a guarantee of generalization.

Before uploading to CVAT, check actual content at the beginning, middle and end
of each MP4 and confirm the expected PPE, scene, visibility and lighting. Keep
corporate footage local unless its transfer to a hosted service is authorized.
