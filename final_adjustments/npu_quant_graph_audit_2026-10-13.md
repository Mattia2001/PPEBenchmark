# YOLO26n 640 PTQ graph audit for MediaTek NPU

Date: 2026-10-13. This is step 1 of the NPU diagnosis, **not** a baseline experiment and not a new model export. The immutable candidates below were read with `npu_quant_audit.py` using `ai_edge_litert.schema_py_generated`; no model file was changed.

| Candidate | SHA-256 | Operators | Convolution bias dtype | Convolution weight granularity |
|---|---|---:|---|---|
| W8A32 dynamic | `e2e2680dda90940135244afa76d946b39510d96efc3241d7860ef66380483b67` | 414 | FLOAT32 in all 102 convolutions | Per-channel INT8 in all 102 |
| W8A8 static | `6a4ce88c1ba746aa15500aebfd3671a978869b77fe65e3869f46e6189917549d` | 446 | INT32 in all 102 convolutions | Per-channel INT8 in all 102 |

## Operator 3 and quantization checks

W8A8 operator **3** is the first `CONV_2D` (the preceding operators are `QUANTIZE`, `TRANSPOSE`, `PAD`). Its input is INT8 with one activation scale (`0.0039170296`) and zero point `-128`. Its 16 output-channel weights are INT8 with 16 scales and zero points all zero; the bias is INT32 with 16 scales and zero points all zero; the output is INT8 with one scale. For the first channel, `0.0039170296 × 0.0641331971 ≈ 0.0002512116`, matching the bias scale. This is the expected LiteRT static INT8 convolution pattern, not an obvious malformed bias. The script checked **all 102** static INT8 convolutions for tensor dtypes, scale counts, quantization axes, zero points, and `bias_scale = activation_scale × weight_scale`; **zero checks failed**. This only validates these quantization invariants, not every possible operator or vendor-specific constraint.

W8A32's first convolution is operator **2**. It has FLOAT32 input, INT8 weights with 16 per-channel scales, FLOAT32 bias, and FLOAT32 output. All 102 convolution biases in this artifact are already FLOAT32. Therefore the earlier suggestion to “keep W8A32 biases in float” cannot, by itself, change this artifact. The MediaTek Neuron diagnostic `Bias should be floating point type` arises while it validates its **lowered module**; we cannot infer from that message that the serialized TFLite bias is INT32. The exact disagreement in lowering/validation remains open.

The 2026-10-12 device log showed W8A32 selecting **0/414** operators for MediaTek, while W8A8 stopped at operator 3 with `Failed to set param of per channel quant params`; both then ran on XNNPACK CPU. The read-only graph audit strengthens the hypothesis of a compiler/backend compatibility problem, but does not prove whether LiteRT 2.2.0 fixes this YOLO model. That requires the next isolated device experiment using a version-matched LiteRT runtime, MediaTek compiler, and dispatch, with placement checked from logs before comparing latency.

The existing Ultralytics export notebook used `quantize='w8a32'` and `quantize=8` with frozen validation images for static calibration. This audit script is separate from that notebook; any alternative recipe will use new artifact names and a new notebook or script.

References: [LiteRT INT8 operator specification](https://developers.google.com/edge/litert/quantization/quantization_spec), [Ultralytics LiteRT export](https://docs.ultralytics.com/integrations/litert), [LiteRT 2.2.0 release notes](https://github.com/google-ai-edge/LiteRT/releases/tag/v2.2.0).
