# Model accuracy versus field behavior

Two complementary evaluations must remain conceptually separate.

## Annotated frozen-v2 evaluation

The held-out v2 test set supports precision, recall, mAP50 and mAP50-95, both
aggregate and per class. These are the primary model-quality measurements for
comparing YOLO26n/s/m/l/x.

All candidates must use the same dataset archive, split, class mapping and
evaluation parameters. Changing the dataset while changing architecture would
prevent causal interpretation.

## Operational field evaluation

Company videos without frame-level ground truth support analysis of:

- detection frame rate;
- confidence and flickering;
- confidence/visibility versus distance;
- bounding-box scale;
- latency, throughput, temperature and energy;
- network and server behavior.

They do not directly support precision, recall or mAP. A missing detection may be
observed qualitatively, but false positives and false negatives cannot be counted
rigorously without annotations.

## Safety-boots limitation

Use genuine safety footwear in the definitive field tests. Trekking boots are a
useful stress case but do not represent the deployment class reliably. Preserve
the exact PPE description in experiment metadata.

## Filtered outputs

If a Kalman or temporal filter is later enabled, export raw detections and
filtered state separately. Accuracy and latency comparisons must identify which
representation is being evaluated.

