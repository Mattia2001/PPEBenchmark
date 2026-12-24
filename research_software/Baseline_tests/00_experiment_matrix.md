# Baseline campaign matrix — draft for the October 26 pilot

Execution plan, not measured evidence. Use the Motorola Edge 60 Pro only. Do not mix exploratory runs or the Samsung hotspot with baseline results. The acquisition ID, artifact hash, schema version and original ZIP hash remain authoritative even if the exported ZIP is renamed.

## C — configuration and ground-truth pilot

| ID | Question | Minimal action |
| --- | --- | --- |
| C01 | Keep safety boots? | **On arrival at the company**, first check whether actual safety boots are available. If so, capture near/mid/far views in the industrial scene, including full body and realistic occlusion; annotate presence and absence. Decide whether the class is reliably observable before the main boots comparisons. If unavailable, defer the boots decision and mark those runs pending; trekking boots may be an exploratory negative/control case but are not ground truth for certified safety footwear. |
| C02 | Freeze settings | Short local and remote pilot with chosen camera orientation/resolution, JPEG quality, confidence/NMS and PPE selection. Freeze settings and APK afterward. |
| C03 (optional) | JPEG/resolution | Paired remote runs changing one factor at a time, only if payload, latency or detection quality may materially change. Keep separate from core runs. |

Keep a time-stamped ground-truth sheet/video annotation for PPE worn, person count, distance or zone, lighting and scene changes. Missing detections do **not** prove PPE absence. Box area is a geometric proxy, not a metric distance. Fix camera position and mark measured distances or zones consistently.

The boots pilot is an on-site gate, **not a prerequisite to traveling on October 26**. A tape measure is suitable for establishing reproducible camera-to-subject marks; record where on the subject the measurement terminates and keep camera position/height unchanged.

## L — local matrix (before remote)

For each of YOLO11n–640, YOLO26n–640 and YOLO26n–960, run these ten configurations: **30 local configurations** total. Exclude `AUTO` because it does not fix the backend.

| Code | Quantization | CPU | GPU | NPU | Artifact note |
| --- | --- | --- | --- | --- | --- |
| F | FP32 | F-C | F-G | F-N | Same FP32 artifact; verify actual placement. |
| H | FP16 | — | H-G | — | GPU FP16 compute using FP32 source artifact; not separate trained weights. |
| D | W8A32 dynamic | D-C | D-G | D-N | CPU uses per-channel; GPU/NPU use per-tensor. Different hashes; no silent CPU fallback for GPU/NPU artifact. |
| S | W8A8 static | S-C | S-G | S-N | PTQ per-tensor artifact; report accuracy loss separately. |

IDs: `L-{11N640|26N640|26N960}-{code}`; example `L-26N640-D-N`. Experimental QAT is not in the core matrix unless explicitly promoted before freeze. Save exact artifact SHA and requested/configured/verified accelerator. Fallback or unsupported backend is an outcome, not a measurement for the intended backend.

Plan **10 minutes of measured acquisition** per configuration after warm-up/countdown, unplugged for energy estimates. Thirty single runs require five hours of capture alone; six remote runs add one hour, before setup/cooldown. Single runs screen candidates, not estimate between-run uncertainty. Repeat key contrasts later if time allows. Counterbalance backend order; record starting thermal/charge state and cooldown, rather than always testing CPU first. Keep scene, PPE, subject distance trajectory and background comparable and log deviations.

## R — remote matrix (last)

| ID | RTX 3050 service | Input | Port |
| --- | --- | ---: | ---: |
| R01 | YOLO26n | 640 | 8081 |
| R02 | YOLO26n | 960 | 8082 |
| R03 | YOLO26s | 640 | 8083 |
| R04 | YOLO26m | 640 | 8084 |
| R05 | YOLO26l | 640 | 8085 |
| R06 | YOLO26x | 640 | 8086 |

Use always-offload, fixed JPEG settings, documented SIM/operator/APN and the actually available 5G/VPN condition (currently DrayTek SSL). WireGuard or public HTTPS is an optional **separate condition**, not a local-campaign prerequisite; never pool network conditions. Record server model SHA, readiness, Prometheus target health, VRAM and co-resident services. GPU utilization/power are shared-device signals, not exclusive per-container figures. R01/R02 are same-model local/remote comparisons; s/m/l/x address capacity scaling.

## Acceptance for each run

1. Before capture: confirm APK/build hash, schema 10, model hash, PPE, backend, countdown/duration, camera/JPEG settings, unplugged battery, network/VPN if remote and annotation ID.
2. After capture: export ZIP, assign a descriptive external name, preserve its internal acquisition ID, back it up twice and compute SHA-256. Recover the journal after any failed export/restart.
3. Run the notebook: require audit PASS or investigate every WARN/FAIL. Check attempts/skips, failures, actual duration, model/backend identity, placement, telemetry coverage and battery samples. A plausible plot is insufficient.
4. For the first industrial pilot, compare raw detections and quality figures with ground truth. For the first remote pilot, verify payload/latency decomposition and error branches. Freeze the notebook only after both pilots.

Select future DRL actions after comparing quality, deadline/failure rate, energy and actual backend, not average latency alone.
