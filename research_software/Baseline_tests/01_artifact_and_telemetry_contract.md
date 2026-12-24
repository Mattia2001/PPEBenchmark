# Artifact and telemetry contract

## Raw artifact policy

The application currently exports `frames.jsonl`, `metadata.json` and
`summary.json`. Preserve all three files for every definitive experiment. The
frame log is the primary source and summaries must be recomputed from it, but a
frame-only analysis is reproducible only if every required experiment-level
field is embedded in the JSONL.

Before deciding to retain only `frames.jsonl`, verify that it contains or can
unambiguously recover:

- acquisition ID and schema version;
- app version and Git commit;
- device, OS and SoC;
- model ID, model hash, input size and class mapping;
- requested and configured accelerator, runtime and fallback reason;
- local/offload strategy;
- camera resolution, JPEG quality and compression settings;
- server model, server software version and endpoint configuration;
- network condition and repetition number.

If these fields remain only in `metadata.json`, the sidecar is part of the raw
dataset and must not be discarded. `summary.json` is convenient but is never the
authoritative source for statistical analysis.

## Required per-frame timestamps and durations

- frame ID and acquisition timestamp;
- capture-to-processing delay;
- preprocessing duration;
- local inference duration;
- postprocessing/NMS duration;
- overlay/display timestamp;
- end-to-end latency;
- in-order/discarded status.

For remote frames also collect:

- image conversion and JPEG encoding duration;
- encoded request size;
- request start and response-complete timestamps on the phone;
- observed RTT or request wall time;
- server queue duration;
- server decode, preprocessing, inference and postprocessing durations;
- response serialization duration and response size;
- overlay/display timestamp on the phone.

Do not subtract an Android timestamp from a server timestamp unless clocks have
been explicitly synchronized and uncertainty is known. Server durations and
client request wall time should be measured with monotonic clocks on their own
hosts.

## Hardware and network state

- CPU usage, RAM usage and available memory;
- battery level, temperature and, where supported, current/power;
- device thermal status;
- configured accelerator and placement/fallback evidence;
- network type, signal information when permission/API support allows it;
- cumulative and per-frame uplink/downlink bytes;
- server GPU utilization and VRAM;
- server CPU, RAM, queue depth and active requests.

## Detection and future policy features

- confidence, class and normalized bounding box for every detection;
- bounding-box width, height and area in pixels;
- normalized PPE/person area;
- detection count and candidates before/after NMS;
- frame entropy and optionally a blur/sharpness indicator;
- association between PPE and person, where available.

The schema must distinguish raw neural-network output from later filtered or
Kalman-smoothed state. Never overwrite the raw observation.

## Versioning

Increment a schema version whenever a field changes meaning. The analysis
notebook should fail clearly on unknown schemas rather than silently mixing
incompatible experiments.

