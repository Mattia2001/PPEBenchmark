# Local experiment protocol

## Objective

Measure app-level admission-to-result-publication latency, throughput, thermal behavior and
whole-device energy for each Motorola model/quantization/accelerator configuration while keeping scene and
application configuration fixed.

## Controlled conditions

- Use the same physical area, camera position, orientation and lighting as far
  as practicable.
- Use the same operator, PPE set and scripted movement.
- Mark the same feasible distances or zones after inspecting the company site; record actual measured values rather than assuming all previously proposed distances are available.
- Record ambient conditions and any meaningful lighting change.
- Fix camera resolution, model threshold, IoU threshold and selected PPE classes.
- Disable unrelated background workloads and automatic system updates.
- Do not charge the phone during measurements intended to compare power use.

## Run sequence

1. Record device, build, model hash, battery and initial temperature.
2. Confirm that the requested accelerator is actually configured and that no
   fallback occurred.
3. Complete warm-up before starting the steady-state run.
4. Execute the scripted movement for 10 minutes of measured acquisition, after the countdown.
5. Export the complete artifact set immediately.
6. Record final temperature and battery state.
7. Allow the device to return to the defined starting-temperature interval.

Randomize or counterbalance the order of CPU, GPU and NPU runs. Always running
CPU first and NPU last would confound accelerator performance with accumulated
heat.

## Distance protocol

Use fixed dwell intervals whenever possible and approach the camera in the same
order. The video should include an unambiguous synchronization event at its
beginning. Store the distance-interval annotation alongside the raw experiment;
do not manually alter frame telemetry.

## Runtime checks

For each frame verify `requested`, `configuredBackend`, `runtimeApi`, accelerator
list and `fallbackReason`. A run with unexpected fallback is a diagnostic run,
not a valid sample for the requested accelerator.

## Outputs

Report warm-up separately from steady-state. The principal local KPI is
admission-to-result-publication latency, not isolated interpreter inference time. Physical display presentation and sensor capture-to-analyzer age are not included in this app-level E2E metric.

