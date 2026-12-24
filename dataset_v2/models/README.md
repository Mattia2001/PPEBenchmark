# Dataset v2 model experiments

Model directories are created after the unified dataset contract is frozen.
The expected first experiments are:

1. YOLO26n at 640 pixels as the controlled v2 baseline;
2. YOLO26n at 960 pixels for small and distant PPE;
3. an optional YOLO26s remote-inference candidate;
4. only then, focused sampling or optimizer ablations.

Every model directory must own its notebooks, run metadata, evaluation reports
and deployment exports. Test results must be reported both in aggregate and by
source.
