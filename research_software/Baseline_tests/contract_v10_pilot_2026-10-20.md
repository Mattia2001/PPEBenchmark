# Schema-10 pilot: YOLO26n 640 FP32 on Motorola Edge 60 Pro

Date: 2026-10-20. Exploratory, sequential, uncontrolled three-run pilot; **not**
the industrial baseline. Source ZIPs are in the user's `Downloads` folder:
`Test contract 1 (NPU).zip`, `Test contract 2 (GPU).zip`, and
`Test contract 3 (CPU).zip`. The read-only auditor is
[`audit_contract_v10.py`](audit_contract_v10.py).

## Contract check

All three exports have acquisition and frame schema version 10, identical
YOLO26n-v2-640 FP32 SHA-256
`a6dbc77ae77382c9cf2d96c4269a063fd5e4537f5f97f2d2d9db85867fa2a571`,
1080p input, 30-fps camera target, and all four PPE classes selected. There
are 6,498 successful rows and one explicit terminal `CANCELLED` row per run;
no `ERROR` or `TIMEOUT` rows. Every successful row has a complete post-NMS
list, valid model-input geometry, person count and derived per-person data.
The raw-box/model-box transform and person area/aspect formulas agree with the
export. There are no duplicate frame/detection IDs or malformed boxes.

Every first admitted frame has `NO_PREVIOUS_RESULT`; all later admitted
frames have an available decision snapshot. Its source is an earlier successful
frame, the saved `sourcePersons` equals that source's exported `personQuality`,
and the recorded publication time precedes the decision time. No causal or
missingness violation was found. The one false-positive `gloves` detection in
the GPU run (`frame_000010`, confidence 0.444) is unassociated with a person,
but still present in `postNmsDetections`: a useful check that unmatched PPE is
not silently discarded. There were otherwise no PPE detections, so these
pilots **do not validate** nonzero per-class counts, variance or disappearance
events under real PPE and multi-person scenes.

Important state-semantics finding in the tested feature version 1:
`decisionContext.sourceAgeMs` is the time
since the previous result was **published**, not the age of the underlying
camera observation. Its median is 5.8 ms NPU, 8.6 ms GPU, and 10.8 ms CPU;
the median time from the source frame's `ADMITTED` timestamp to the next
decision is 44.1, 73.4, and 335.5 ms respectively. Thus the current age field
is correct for *availability* but misleading as a visual-scene freshness
feature, especially on CPU. Before freezing PPO inputs, add a separate
monotonic `sourceAdmissionAgeMs` (or a verified sensor-capture age), version
the feature definition, and repeat the pilot. This was implemented afterward
as `sourceAdmittedElapsedNs` and `sourceAdmissionAgeMs` in feature version 2;
the three ZIPs in this report remain version 1. Do not reinterpret old
`sourceAgeMs` values.

## Preliminary performance

All timing numbers below are milliseconds. Latency is
`timingTrace.stageDurationsMs.admissionToPublication`; quantiles use successful
frames. Invocation is `localInvoke`. FPS is successful frames divided by the
observed acquisition interval, with an approximate steady-state rate computed
after excluding the first admitted frame. The samples are not paired.

| Backend | Successful frames | Observed interval | E2E p50 / p95 | Invoke p50 / p95 | Preprocess p50 | Observed FPS | Approx. post-first-frame FPS |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| NPU | 3,043 | 156.6 s | 38.5 / 46.9 | 7.7 / 10.9 | 21.2 | 19.4 | 22.2 |
| GPU | 3,050 | 227.7 s | 65.9 / 75.6 | 32.9 / 39.8 | 22.0 | 13.4 | 13.5 |
| CPU | 405 | 136.7 s | 326.0 / 346.2 | 298.8 / 319.3 | 19.0 | 3.0 | 3.0 |

The NPU median E2E is about 42% lower than GPU here; its median model
invocation is about 4.3 times faster. Both accelerated paths remain below the
200 ms design target at p95 in this pilot. The first-frame initialization and
warm-up are separate: 19.34 s NPU, 1.80 s GPU, and 0.44 s CPU. Their first
frames have `localDispatchToPreprocess` of 19.43 s, 1.92 s, and 0.80 s,
respectively. This explains the extreme max E2E and why the mean, especially
for NPU, should not represent steady-state latency.

`configuredBackend` matches the requested backend and `fallbackReason` is
null on every successful row. Nevertheless, `acceleratorPlacementVerified` is
false for the GPU and NPU rows: these JSONLs alone do not prove operator-level
placement. Prior independent delegate/compilation diagnostics remain the
placement evidence. Do not promote a backend claim solely from these timings.

## Energy and conditions

All runs were unplugged (`batteryPlugged=0`) and `thermalStatus=0`; battery
percentage stayed at 100, so it is uninformative. The read-only calculation
[`energy_pilot_2026_10_20.py`](energy_pilot_2026_10_20.py) integrates the
1 Hz discharge current and voltage with the trapezoidal rule. Counter and
current-integral charge estimates agree within roughly 3%:

| Backend | Battery-sample interval | Counter Δ | Integrated current | Estimated whole-device mean power | Approx. whole-device energy per successful frame |
| --- | ---: | ---: | ---: | ---: | ---: |
| NPU | 156.7 s | 37 mAh | 37.3 mAh | 3.86 W | 0.055 mWh |
| GPU | 227.8 s | 67 mAh | 68.1 mAh | 4.85 W | 0.101 mWh |
| CPU | 137.1 s | 34 mAh | 33.1 mAh | 3.86 W | 0.363 mWh |

The GPU run's estimated mean device power is about 1.0 W above NPU; CPU draws
about as much device power as NPU but delivers far fewer results, making its
raw energy/result ratio much higher. These are **not** incremental accelerator
watts or model joules: display, camera, OS, cold start, unequal durations,
different scene motion and serial order are included. No idle-camera baseline
was subtracted, and the battery gauge is not a laboratory power meter.

Battery temperature and voltage stayed exactly at 26.9 °C and 4507 mV
throughout NPU/GPU, despite the changing charge counter. In the CPU run the
reported temperature jumped from 26.9 to 31.9 °C in one sample at 63.5 s,
and voltage later fell to 4400 mV. This looks like delayed/coarse telemetry,
not evidence of an instantaneous 5 °C CPU-induced jump. The raw Android
`thermalHeadroom` values moved from 0.400→0.481 NPU, 0.450→0.602 GPU, and
0.554→0.608 CPU, but the serial test order prevents attributing the trend to
one backend. No thermal warning status was reported. Repeat with stabilized
start conditions and counterbalanced order before claiming an energy or
temperature advantage.

## Before baseline

1. Exercise real PPE, at least two people, disappearance/reappearance and
   entry/exit to validate non-null temporal features and track resets.
   Verify the new feature-version-2 source-admission age on a short acquisition
   before state freeze.
2. Keep schema-9 and schema-10 parsing distinct in the forthcoming notebook.
3. Repeat backend comparisons with controlled starting battery/temperature,
   matched duration and scene, plus repeated or counterbalanced run order.
4. Deploy the additive `allDetections`/`postprocess` remote API with YOLO26x,
   then verify the same contract on an offloaded acquisition.
