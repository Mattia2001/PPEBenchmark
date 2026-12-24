# Definitive baseline pre-test checklist

Do not start the full matrix until every mandatory item is checked.

## Software freeze

- [ ] Mobile Git commit recorded.
- [ ] Server Git commit and container image recorded.
- [ ] JSONL schema version frozen and documented.
- [ ] Model IDs, SHA-256 hashes and class mapping recorded.
- [ ] NPU plugin hashes and release/debug packaging status recorded.
- [ ] Analysis notebook can parse a representative export.

## Telemetry

- [ ] End-to-end and stage-level durations are exported.
- [ ] Warm-up is identifiable and separable.
- [ ] Requested/configured backend and fallback are exported.
- [ ] Detection boxes, confidences and pixel/normalized areas are exported.
- [ ] Hardware, thermal and battery metrics are exported.
- [ ] Remote queue, server inference and traffic metrics are exported.
- [ ] Failed, timed-out and discarded frames remain visible.
- [ ] `metadata.json` is retained unless all required context is in JSONL.

## Experimental controls

- [ ] Scene, distances, PPE and movement script defined.
- [ ] Genuine safety footwear available for definitive PPE tests.
- [ ] Camera, thresholds and compression parameters frozen.
- [ ] Starting-temperature interval defined.
- [ ] Minimum run duration and cooling rule defined.
- [ ] At least three repetitions scheduled.
- [ ] Run order randomized or counterbalanced.
- [ ] LAN and 5G/VPN remote conditions labeled separately.

## Validation before scale-up

- [ ] One short CPU run parses correctly.
- [ ] One short GPU run parses correctly.
- [ ] One short NPU run proves no fallback.
- [ ] One remote run reconciles client E2E with server stage durations.
- [ ] Grafana/Prometheus data are present for the remote run.
- [ ] Derived summaries match independent manual spot checks.

## After each run

- [ ] Raw files copied to the correct configuration/repetition directory.
- [ ] File hashes recorded.
- [ ] Initial/final temperature and notes completed.
- [ ] No raw file manually edited.
- [ ] Backup completed before the next experiment.

