# Reproducibility and statistical analysis

## Repetitions

The first pass is one 10-minute run per configuration (screening). For any
definitive comparative claim, plan at least three independent runs of the
key configurations if time permits. A repetition has its own initial-state
record; three windows cut from one acquisition are not repetitions. Report
single-run configurations as descriptive only. Inspect the minute-bin plot
for thermal drift; extend selected runs if 10 minutes cannot reveal it.

## Run order and starting state

- Randomize or counterbalance configuration order.
- Define an acceptable initial-temperature interval.
- Record battery state and ambient conditions.
- Apply a cooling period rather than a fixed wait if the device has not returned
  to the starting interval.
- Keep server load and network condition explicit.

## Statistics

For inference and end-to-end latency report:

- mean, median, standard deviation and interquartile range;
- p95 and p99;
- minimum and maximum;
- deadline rates for 100, 150 and 200 ms;
- effective processed FPS;
- jitter and discarded/failed-frame rate.

For hardware and network behavior report temperature change, power/energy when
available, CPU/RAM/GPU usage, uplink/downlink bytes, queue duration and RTT.

## Unit of analysis

Frames from the same run are temporally correlated. Do not treat thousands of
frames as thousands of independent experimental repetitions. Compare run-level
summaries and, where useful, use bootstrap confidence intervals that preserve
time blocks or operate across independent runs.

## Naming convention

Use a stable identifier such as:

```text
YYYYMMDD_device_model_input_backend_network_repNN
```

Keep the application-generated acquisition ID in metadata as the immutable join
key. Give the exported ZIP a descriptive name **before** hashing/backing it up;
if renamed afterward, record the new filename against the same content hash.

