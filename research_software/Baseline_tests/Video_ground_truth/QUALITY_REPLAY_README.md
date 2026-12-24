# Shared-frame quality replay

The local notebook `01_prepare_quality_frames.ipynb` extracts upright PNGs from the
original videos and reads the CVAT XML ZIPs. The pilot output is
`quality_frames_v1/`: 87 frames from `morning_B_allPPE_outbound`, with 435 boxes.
Neither inference runner is launched by the notebook.

Inputs shared by both runners: `frames.csv`, `ground_truth_boxes.csv`,
`run_manifest.json`, and `frames/`. The stable join key is `frame_key` in CSV,
`frameKey` in JSONL. Predictions are flat, pre-association detections with
`xyxy` in the original upright PNG pixel coordinate system.
Both models may emit `safety_boots`, but this corpus has no boots ground truth;
exclude that class from accuracy scoring rather than counting it as a false
positive.

## Local runner (pilot completed)

`QualityReplayNpuTest` in the Android instrumentation source uses the
production `YoloDetector` preprocessing, LiteRT FP32 artifact, NMS and NPU
configuration. It rejects a CPU fallback. It compiled successfully, and
the pilot was run on 2026-11-10: 87/87 frames produced predictions, with NPU
configured and no fallback. The resulting file is
`quality_frames_v1/local_npu_1794304856129.jsonl`. For later runs, use the
matching debug app and androidTest APK, then `stage_local_quality.ps1` with the
replay root and ADB serial. Without `-Execute`, that script only copies files
to the phone. With `-Execute`, it runs the instrumentation test. The result
JSONL is in the app's external `quality_replay/` directory. Use an explicit
ADB serial when multiple transports for the same Motorola are connected.

The runtime's `configuredBackend=NPU` and null fallback confirm that the NPU
configuration was accepted; they do not by themselves prove hardware-level
operator placement (`placementVerified` remains a separate limitation).

## Remote runner (pilot completed)

`run_remote_quality.py` can run either on the GPU host against loopback or on
a VPN client against the exposed API. It requires Python with Pillow and
httpx, the same replay directory, a `--server` URL, and a new `--output` JSONL
path. It checks `/v1/status` for `yolo26n-ppe-v2-960`, sends each frame in
sequence, and retains the server artifact identity in its manifest. Use
`--expected-sha256` after recording the intended deployed artifact hash.
The remote pilot was run from Termux on the Motorola over VPN on 2026-11-11;
`quality_frames_v1/remote_yolo26n960.jsonl` contains 87/87 predictions for
`yolo26n-ppe-v2-960` (SHA-256
`1d2aa9e26452c7413c279a018f050ef291f42b8d67dd60defc48161dc9a8b540`).
If only the Motorola's VPN works, use
`termux_remote_quality.py prepare` on the laptop to create a compact ZIP of
the JPEG80 frames and the standard-library-only Termux runner. The ZIP
retains `frameKey`, original dimensions and a SHA-256 for each JPEG. On the
phone, extract it into Termux home, run `--max-frames 2` first, then rerun
without that limit to resume and complete the corpus. The phone runner checks
the deployed YOLO26n-960 artifact hash before sending anything. Copy its
JSONL back to the laptop for scoring. The phone/VPN path is for detection
quality only; its transport times are not a controlled latency benchmark.

The PNG is downscaled to 720p and JPEG-encoded at quality 80. This reproduces
the intended payload resolution/quality but not the exact camera ISP or Android
JPEG encoder. The comparison of detection quality is valid as a controlled
same-frame replay, with that approximation documented. Running on the GPU
host avoids transport delays; running from the phone is also valid for the
same-frame quality comparison when the laptop VPN is unavailable.

Do not choose models, thresholds, or the RL policy using the reserved `test`
videos. The first run used the `train` B pilot. A second corpus,
`quality_frames_A_v1/`, contains 84 `train_morning_A_noVest` and 54
`val_afternoon_A_allPPE_outbound` frames. Both runners completed all 138
frames on 2026-11-11. The reserved `test` videos remain unused.

## Pilot validation

`score_quality_replay.py` validates frame keys and coordinates, then performs
class-wise one-to-one matching at IoU 0.5 using the app's confidence threshold
0.25. This is **not mAP** and is not a held-out test result:

| Class | TP | FP | FN | Precision | Recall |
| --- | ---: | ---: | ---: | ---: | ---: |
| person | 87 | 0 | 0 | 1.000 | 1.000 |
| helmet | 82 | 9 | 5 | 0.901 | 0.943 |
| safety_vest | 87 | 0 | 0 | 1.000 | 1.000 |
| gloves | 13 | 22 | 161 | 0.371 | 0.075 |

The remote YOLO26n-960 pilot, scored identically on the same 87 frames, gives:

| Class | TP | FP | FN | Precision | Recall | Mean matched IoU |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| person | 87 | 6 | 0 | 0.935 | 1.000 | 0.908 |
| helmet | 86 | 7 | 1 | 0.925 | 0.989 | 0.820 |
| safety_vest | 85 | 0 | 2 | 1.000 | 0.977 | 0.789 |
| gloves | 26 | 2 | 148 | 0.929 | 0.149 | 0.682 |

Glove TP/FP/FN by consecutive thirds of the outbound video are local
`13/16/45`, `0/6/58`, `0/0/58`, versus remote `19/1/39`, `7/1/51`,
`0/0/58`. The remote advantage is therefore limited to the first two thirds;
neither model detects gloves in the last third at its deployment threshold.
The two configurations differ in model resolution, runtime and payload
preprocessing; this comparison must not be interpreted as a pure GPU-vs-NPU
effect. These are train-video pilot counts, not held-out mAP or proof of a
general offloading benefit.

The glove figures require further review of threshold and box localization.
Raw glove predictions decline from 29 in the first third of this outbound
sequence to 6 in the middle and 0 in the last third, consistent with increasing
distance. Do not generalize this single train-video pilot to all scenarios.

## Scenario A replay (same frames per model)

Deployment-threshold, one-to-one IoU 0.5 pilot counts for `gloves`:

| Video | Local NPU TP/FP/FN | Remote TP/FP/FN | Local recall | Remote recall |
| --- | ---: | ---: | ---: | ---: |
| Morning A, no vest (train, 84 frames) | 46/0/122 | 88/4/80 | 0.274 | 0.524 |
| Afternoon A, all PPE, outbound (val, 54 frames) | 33/10/75 | 74/12/34 | 0.306 | 0.685 |

On the afternoon outbound video's final 18 frames, local matched `0/36`
annotated gloves and remote matched `19/36`. The time thirds of the morning
no-vest video are not distance bins because it includes an outbound and return
motion. The remote advantage is larger in these A samples than in the B pilot,
where both models missed all gloves in the final third. However, the videos
also vary in PPE condition and illumination. These observations support an
offloading-quality hypothesis, not a universal switching distance. No test
split or held-out mAP has been evaluated. The remote 720p JPEG80 surrogate and
local upright PNG differ in preprocessing; the result compares deployment
configurations, not accelerators in isolation.
