# Remote experiment and network protocol

## Objective

Separate compute-service performance from network transport and measure the
app-level admission-to-result-publication cost of full offloading.

## Server controls

- Record server Git commit, container image identifier and model SHA-256.
- Fix confidence, IoU, input size and maximum concurrency.
- Record GPU model, driver, CUDA, PyTorch and Ultralytics versions.
- Warm the model before the measured steady-state interval.
- Start from an idle or explicitly defined background-load condition.
- Confirm Prometheus targets and Grafana data collection before every run.
- Record queue depth, request count, failures, GPU utilization and VRAM.

## Network conditions

Core remote condition: Motorola on 5G via the VPN actually available at test time
(currently DrayTek SSL). Document SIM/operator and route. If company LAN/Wi-Fi,
WireGuard or a public HTTPS endpoint becomes available, treat it as a separate
optional condition; do not delay local runs or pool observations across paths.

Record access technology, signal conditions, VPN use, IP route, RTT and payload
size. Avoid describing LAN results as 5G behavior. Network conditions can change
within one run, so retain their frame-level samples when available.

## Latency decomposition

The mobile client should measure encoding plus complete request wall time. The
server should return its queue, decode, preprocessing, inference, postprocessing
and serialization durations. The phone records response handling and result
publication. This allows a diagnostic decomposition without asserting synchronized
client/server clocks:

```text
admission → JPEG encode end → request build → HTTP start
          → response body end → response parse end → result publication
HTTP wall time - reported server residence ≈ transport + protocol/scheduling residual
```

The residual network estimate includes protocol and client/server scheduling
overheads; it must not be presented as pure radio latency.

## Same-model controls

Deploy YOLO26n 640 and YOLO26n 960 before interpreting s/m/l/x results. Comparing
the same checkpoint locally and remotely quantifies location cost; comparing
n/s/m/l/x on the same server quantifies architecture cost.

## Failure handling

Keep timeouts, HTTP errors, queue rejections and discarded frames in the raw
data. A successful-frame-only latency distribution would hide precisely the
conditions relevant to an adaptive policy.

