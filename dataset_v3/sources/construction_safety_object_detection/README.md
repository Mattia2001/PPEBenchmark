# Construction Safety Object Detection

Status: **complete Colab pipeline ready; audit and experiment not yet run**.

Candidate contribution: `gloves` and, only after semantic verification,
`safety_boots`. Other compatible boxes may be retained solely to prevent
false-background annotations; they are not v3 optimization targets.

Pipeline:
`../../pipelines/colab_v3_construction_safety_yolo26n.ipynb`.

The source-to-canonical mapping used by the pipeline is provisional until the
generated deterministic samples confirm that `safety shoes` is semantically
compatible with the accepted `safety_boots` class. The pipeline records this
decision explicitly and applies minimum-support gates before GPU training.
