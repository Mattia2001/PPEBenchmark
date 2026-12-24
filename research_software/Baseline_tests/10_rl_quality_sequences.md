# Quality sequences and initial recurrent-PPO scope

Planning note, 2026-10-22. This records the user's accepted direction and the
proposed data-collection method; it does not introduce an app feature or freeze
the final RL reward.

## Accepted decisions

- Start with SB3-Contrib RecurrentPPO and its supported LSTM policy. GRU remains
  an optional later comparison, rather than a prerequisite for the first agent.
- Do not prohibit remote inference solely because it exceeds the local
  100/150/200 ms latency targets. Offloading may be appropriate when local PPE
  detection becomes inadequate, despite a slow smartphone-to-server path.
- Preserve remote latency, result age, errors and timeout measurements. Relaxing
  an application latency target does not make responses instantaneous, eliminate
  finite transport timeouts, or justify an unbounded request queue.
- The SSL VPN is currently the available access path. Its isolated contribution
  to end-to-end latency has not been established by a controlled comparison;
  avoid attributing the entire delay to the VPN in experimental conclusions.

## Sources of quality evidence

Public annotated images support detector-quality checks and comparisons on
identical inputs. Images used to fit YOLO are not independent detector test data.
Any images or sequences used to train/select the RL policy also cannot serve as
its untouched final evaluation set, even if YOLO originally held them out.

Temporal quality, disappearance/reappearance, occlusion and scene changes require
real sequences. Unrelated still images arranged in an arbitrary order do not
provide representative temporal dynamics for LSTM training. Relevant public
videos can supplement a corpus; sequences recorded with the Motorola in the
industrial setting provide direct evidence for the target conditions.

Collect a manageable, dedicated corpus with approach/retreat, stationary distance
intervals, PPE visibility changes, exits/re-entry and representative backgrounds.
The corpus need not include video from every performance baseline. Simultaneous
recording adds encoding/storage work and may alter camera configuration, latency,
power and thermals. Record recording-enabled status and evaluate its overhead if
it is later enabled during performance measurements.

## Common source frames and annotation

1. Preserve clean camera video without UI or burned-in detection boxes. An overlay
   video can be generated later for inspection and is not the inference source or
   ground truth. A clean video from the camera app is a possible initial capture
   method, provided camera, orientation, field of view, resolution and relevant
   recording settings are recorded and their representativeness is checked.
2. Decode deterministic frame sequences once, retaining video hash, frame index,
   presentation timestamp, dimensions and extraction settings. Preserve sequence
   identity and elapsed times; do not independently sample frames for each model.
3. Run all compared local and remote artifacts on those same source frames using
   their declared preprocessing. Record artifact hash and transforms. Model
   input dimensions and remote JPEG encoding may differ according to deployment;
   distinguish those effects from using a different source scene.
4. Create reviewed reference annotations for the chosen sequences or explicit
   annotated intervals, including classes, boxes and visibility/ignore rules.
   Model predictions may assist annotation but are not reference truth by default.
   Keep unannotated frames explicitly unlabelled; missing annotations are not
   negative examples. Sample sufficiently densely in selected intervals to study
   temporal disappearance and flickering; isolated widely spaced labels alone
   cannot validate those phenomena.
5. Split by complete recordings/scenarios, with related frames kept in one split.
   Reserve independent sequences for final policy evaluation.

The current mobile code exports `imageReference = null` for local and remote
results. An optional app capture mode is a proposal, not yet implemented. If the
goal is to match existing live JSONL detections to camera pixels, a video requires
verified temporal and geometric alignment with the analyzer stream. A parallel
CameraX VideoCapture stream does not by itself prove one-to-one frame identity.
An alternative for the quality corpus is to replay every candidate on common
decoded video frames and create a new aligned detection table; this does not
require those frames to equal the originally admitted live frames.

## Environment and reward consequences

Ground-truth quality and schema-10 confidence/stability features have different
roles: the latter are policy observations and proxies, not labels of correctness.
Preserve the causal timing rules in the mobile offloading-state-feature contract.
The simulator must publish a remote result only after its modeled completion
time, and account for scene evolution while the request is in flight.

Reward weights remain open. With only detection quality rewarded, an unconstrained
policy may reasonably select the most accurate remote model almost always. To
study selective offloading, explicitly define the preference for acceptable
local results versus the additional resource cost or delay of remote inference.
A hard remote deadline is not required to express that preference. Measure and
report freshness even if its reward weight is initially zero.

## Optional extra study: local-data adaptation of YOLO26n

After the manual annotations and their quality checks are complete, evaluate
fine-tuning the existing YOLO26n checkpoint on the locally recorded workplace
frames. This is a separate experiment, not a prerequisite for the initial RL
agent or a retroactive change to the completed baseline matrix. Retraining from
scratch is a later alternative only if there is a clear reason to test it.

- Use only the frozen **train** videos for weight updates and **validation**
  videos for model/epoch selection. Keep related frames together; do not make a
  random frame-level split or use final-test labels for tuning.
- Compare the original checkpoint and the adapted model on the same annotated
  **final-test** frames, using the same evaluation settings. Report per-class
  precision/recall and mAP, particularly for gloves and small/distant PPE, and
  inspect false positives and performance at different scales/lighting.
- Record source checkpoint, video/frame split, annotation and training versions,
  hyperparameters, seeds, and artifact hashes. If the adapted model is exported
  to mobile, measure its latency, energy and accelerator compatibility separately.
- Treat any RL policy using predictions from the adapted model as a new policy
  variant; regenerate its aligned predictions/quality evidence. Do not infer its
  behavior from baseline JSONL produced by the original detector.

The corpus covers one workplace and mainly one operator. Even a positive result
would demonstrate adaptation to this domain, not generalization to other sites.

## References

- [SB3-Contrib RecurrentPPO (LSTM)](https://sb3-contrib.readthedocs.io/en/master/modules/ppo_recurrent.html)
- [CameraX video capture](https://developer.android.com/media/camera/camerax/video-capture)
- [CameraX use cases](https://developer.android.com/media/camera/camerax/architecture)
- [Causal observation contract](../PPEMobilePlatform/docs/offloading-state-feature-contract.md)
