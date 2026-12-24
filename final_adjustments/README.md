# Final model adjustments

This directory contains the final controlled experiments performed after the
public-dataset expansion phase. The frozen reference is YOLO26n trained at
640x640 on SH17 + Pictor-PPE + Construction-PPE v2.

Experiments are ordered so that one factor changes at a time:

1. YOLO26n 640 with glove-aware 2x oversampling;
2. YOLO26n 960 without oversampling;
3. YOLO26n 960 with glove-aware 2x oversampling, only if both preceding
   experiments justify it.

The first experiment has priority because it can improve the weak `gloves`
class without increasing the inference input or expected mobile latency.

See [oversampling_gloves_2x_640/README.md](oversampling_gloves_2x_640/README.md)
for its frozen protocol and promotion criteria.

The second experiment is available in
[input_960_no_oversampling/README.md](input_960_no_oversampling/README.md). It
reconstructs the frozen-v2 membership from the original image sources at a true
maximum side of 960 pixels; it does not upscale the already-reduced 640 corpus.

The completed 640 glove-aware 2x experiment improved glove mAP50-95 from
0.331322 to 0.349364 (+0.018042), but did not reach the frozen 0.38 promotion
target. It remains an informative candidate rather than the promoted mobile
model.

Server-side architecture scaling is covered by
[`YOLO26 server dataset v2/`](YOLO26%20server%20dataset%20v2/). Its controlled
Colab pipeline trains YOLO26s/m/l/x on the same frozen 640-pixel v2 contract,
compares each candidate with YOLO26n and packages the best PyTorch checkpoint
for remote deployment without TFLite conversion or quantization.
