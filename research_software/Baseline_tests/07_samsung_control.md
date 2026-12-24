# Samsung device controls

The complete matrix targets the Motorola Edge 60 Pro because it exposes CPU,
GPU and NPU paths. A limited Samsung S23 control remains valuable for documenting
edge-device heterogeneity and checking that conclusions are not specific to one
SoC.

Minimum controls:

| ID | Device | Model | Input | Accelerator |
| --- | --- | --- | ---: | --- |
| S01 | Samsung S23 | YOLO26n | 640 | CPU |
| S02 | Samsung S23 | YOLO26n | 640 | GPU |

Use the same app commit, model hash, thresholds, camera setup, PPE sequence and
statistical protocol used on the Motorola. Previous exploratory Samsung runs are
useful context but should not replace controlled repetitions if their software or
experimental contract differs.

These controls can support two thesis claims:

1. hardware heterogeneity materially changes local inference behavior;
2. a dynamic policy is preferable to a device-independent static rule.

The Samsung has no equivalent verified NPU path, so an NPU row should not be
fabricated through a CPU fallback.

