# Offloading research software

This directory preserves the thesis software originally developed in the
workspace's `Baseline_tests/` and `Offloading_tests/` directories:

- `Baseline_tests/rl_simulator/`: Gymnasium environments, RecurrentPPO training,
  causal replay, Lucas–Kanade tracking, policy export, and tests.
- `Baseline_tests/Video_ground_truth/`: frame preparation and local/remote
  quality-replay runners.
- `Baseline_tests/`: baseline export analysis and supporting scripts.
- `Offloading_tests/`: field-export analysis, annotation import, sampling,
  aggregation, and tests.

The original relative hierarchy is retained so the source modules can be
inspected together. This is a source snapshot, **not a self-contained dataset**.
Scripts that consume recorded video, annotations, mobile exports, or model
checkpoints still need those inputs supplied separately; some workflow notes
refer to their original workspace paths. Notebook execution outputs have been
cleared in this copy. No original workspace files were changed.
