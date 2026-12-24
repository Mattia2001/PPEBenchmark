# Baseline experimental plan

This directory contains the frozen planning documents and, later, the raw
artifacts for the local and remote PPE inference baselines. The objective is to
measure accuracy-related behavior, latency, energy, thermal effects and network
costs before defining the action space and reward of the adaptive-offloading
agent.

No final baseline run should begin until the telemetry contract and the pre-test
checklist have been approved. Adding fields after data collection would force the
experiments to be repeated.

## Documents

1. [Revised experiment matrix](00_experiment_matrix.md)
2. [Artifact and telemetry contract](01_artifact_and_telemetry_contract.md)
3. [Local experiment protocol](02_local_experiment_protocol.md)
4. [Remote experiment and network protocol](03_remote_experiment_protocol.md)
5. [Cold start, warm-up and accelerator placement](04_warmup_and_placement.md)
6. [Repetitions and statistical analysis](05_reproducibility_and_statistics.md)
7. [Model accuracy versus operational behavior](06_accuracy_vs_field_behavior.md)
8. [Samsung control experiments](07_samsung_control.md)
9. [Pareto analysis and DRL action space](08_pareto_and_rl_actions.md)
10. [Pre-test checklist](09_pre_test_checklist.md)
11. [Quality sequences and initial recurrent-PPO scope](10_rl_quality_sequences.md)

The raw exports must remain immutable. Derived CSV, Parquet files, plots and
notebook outputs should be written to a separate `analysis_output` directory.

## Single-experiment schema-10 notebook

[`schema10_single_experiment_analysis.ipynb`](schema10_single_experiment_analysis.ipynb)
is a standalone Colab notebook for one exported acquisition ZIP at a time.
Edit `ZIP_FILENAME` in its first code cell, keep `ZIP_SOURCE="upload"`, run all
cells and upload the matching ZIP. Alternatively set `ZIP_SOURCE="drive"` and
`DRIVE_DIRECTORY` for a ZIP already in Google Drive. The notebook checks all
four raw members, hashes them, extracts copies to temporary storage, audits
schema and accounting, then writes CSV tables, figures and `report.json` to
`analysis_output/<descriptive-name>_<zip-hash>/`. By default it downloads a
ZIP containing **derived outputs only**; keep the original ZIP separately.

The notebook separates successful latency from timeout/error/cancellation
rates, reports all-success and post-first-success statistics, uses the
independent battery stream, and declines to estimate discharge energy while
plugged. Its latency timeline is complemented by an ECDF against the 100/150/200 ms
deadlines and non-overlapping minute bins for median/P95 latency and effective
FPS; failures remain visible in the outcome/attempt figures and tables rather
than being folded into successful-frame latency. Schema-10 feature version 1 and old exports without monotonic session
timestamps remain readable but receive explicit warnings; unknown schema
versions fail. The analysis source is
[`schema10_colab_analysis_source.py`](schema10_colab_analysis_source.py),
mechanically converted by `build_schema10_notebook.py` so the notebook remains
auditable and self-contained. This notebook analyzes *one run*: later
cross-run comparisons must treat independent sessions, not correlated frames,
as experimental replicates.

The 15-minute no-PPE recovery export passes the audit and exercises the local
branch. Freeze the notebook only after an annotated industrial PPE pilot and a
remote pilot with representative network failures exercise the corresponding
quality and transport branches.

