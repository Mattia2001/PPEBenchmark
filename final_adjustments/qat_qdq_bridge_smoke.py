"""Small ONNX Q/DQ -> LiteRT conversion gate; not a YOLO or NPU proof.

Run with Python 3.12 and onnx2tf 2.6.9 in an isolated environment.
The generated model deliberately uses one scale per quantized tensor.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
from collections import Counter
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
from ai_edge_litert.interpreter import Interpreter
from onnx import TensorProto, helper, numpy_helper


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def make_qdq_model(path: Path) -> None:
    # Activation Q/DQ and already-quantized constant weights mimic the ONNX
    # Q/DQ structure. This is intentionally tiny and does not mimic YOLO heads.
    rng = np.random.default_rng(20261013)
    weight = rng.normal(0, 0.08, (4, 3, 3, 3)).astype(np.float32)
    weight_scale = np.array(0.004, dtype=np.float32)
    weight_int8 = np.clip(np.rint(weight / weight_scale), -127, 127).astype(np.int8)
    bias = np.zeros(4, dtype=np.float32)
    activation_scale = np.array(0.02, dtype=np.float32)
    output_scale = np.array(0.03, dtype=np.float32)
    zero = np.array(0, dtype=np.int8)
    initializers = [
        numpy_helper.from_array(activation_scale, "activation_scale"),
        numpy_helper.from_array(weight_scale, "weight_scale"),
        numpy_helper.from_array(output_scale, "output_scale"),
        numpy_helper.from_array(zero, "zero"),
        numpy_helper.from_array(weight_int8, "weight_int8"),
        numpy_helper.from_array(bias, "bias"),
    ]
    nodes = [
        helper.make_node("QuantizeLinear", ["input", "activation_scale", "zero"], ["input_int8"]),
        helper.make_node("DequantizeLinear", ["input_int8", "activation_scale", "zero"], ["input_fq"]),
        helper.make_node("DequantizeLinear", ["weight_int8", "weight_scale", "zero"], ["weight_fq"]),
        helper.make_node("Conv", ["input_fq", "weight_fq", "bias"], ["conv_float"]),
        helper.make_node("QuantizeLinear", ["conv_float", "output_scale", "zero"], ["output_int8"]),
        helper.make_node("DequantizeLinear", ["output_int8", "output_scale", "zero"], ["output"]),
    ]
    graph = helper.make_graph(
        nodes,
        "per_tensor_qdq_conv_gate",
        [helper.make_tensor_value_info("input", TensorProto.FLOAT, [1, 3, 16, 16])],
        [helper.make_tensor_value_info("output", TensorProto.FLOAT, [1, 4, 14, 14])],
        initializer=initializers,
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
    model.ir_version = 10
    onnx.checker.check_model(model)
    onnx.save(model, path)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--audit-existing", action="store_true")
    args = parser.parse_args()
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    onnx_path = output_dir / "smoke_qdq_per_tensor.onnx"
    lite_dir = output_dir / "litert"
    if not args.audit_existing:
        if onnx_path.exists() or lite_dir.exists():
            raise SystemExit("Refusing to overwrite an existing smoke artifact directory")
        make_qdq_model(onnx_path)
        subprocess.run(
            ["onnx2tf", "-i", str(onnx_path), "-o", str(lite_dir), "-v", "error"],
            check=True,
        )
    candidates = sorted(lite_dir.rglob("*_float32.tflite"))
    if len(candidates) != 1:
        raise RuntimeError(f"Expected one LiteRT artifact, found: {candidates}")
    lite_path = candidates[0]
    x = np.random.default_rng(11).uniform(-1.0, 1.0, (1, 3, 16, 16)).astype(np.float32)
    expected = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"]).run(None, {"input": x})[0]
    interpreter = Interpreter(model_path=str(lite_path))
    interpreter.allocate_tensors()
    inp, out = interpreter.get_input_details()[0], interpreter.get_output_details()[0]
    input_data = x if tuple(inp["shape"]) == x.shape else x.transpose(0, 2, 3, 1)
    interpreter.set_tensor(inp["index"], input_data)
    interpreter.invoke()
    actual = interpreter.get_tensor(out["index"])
    if actual.shape != expected.shape and actual.shape == (1, 14, 14, 4):
        actual = actual.transpose(0, 3, 1, 2)
    if actual.shape != expected.shape:
        raise RuntimeError(f"Output mismatch: ONNX {expected.shape}, LiteRT {actual.shape}")
    operations = interpreter._get_ops_details()
    op_histogram = Counter(op["op_name"] for op in operations)
    tensor_details = interpreter.get_tensor_details()
    int8_tensors = sum(detail["dtype"] == np.int8 for detail in tensor_details)
    dtype_by_index = {detail["index"]: detail["dtype"] for detail in tensor_details}
    int8_conv_outputs = sum(
        dtype_by_index.get(index) == np.int8
        for op in operations if op["op_name"] in {"CONV_2D", "DEPTHWISE_CONV_2D"}
        for index in op["outputs"]
    )
    max_abs_error = float(np.max(np.abs(expected - actual)))
    numerical_parity = bool(np.isfinite(actual).all() and max_abs_error <= 0.02)
    int8_convolution = int8_conv_outputs > 0
    input_contract = tuple(inp["shape"]) == (1, 3, 16, 16)
    report = {
        "purpose": "synthetic Q/DQ conversion gate, not a YOLO or MediaTek NPU proof",
        "onnx": str(onnx_path),
        "onnxSha256": sha256(onnx_path),
        "litert": str(lite_path),
        "litertSha256": sha256(lite_path),
        "onnxOps": Counter(node.op_type for node in onnx.load(onnx_path).graph.node),
        "litertOps": op_histogram,
        "int8TensorCount": int8_tensors,
        "int8ConvOutputCount": int8_conv_outputs,
        "inputShape": inp["shape"].tolist(),
        "outputShape": out["shape"].tolist(),
        "maxAbsError": max_abs_error,
        "numericalParityPass": numerical_parity,
        "int8ConvolutionPass": int8_convolution,
        "inputContractPass": input_contract,
        "deploymentGraphGatePass": numerical_parity and int8_convolution and input_contract,
    }
    print(json.dumps(report, indent=2, default=dict))
    if not report["deploymentGraphGatePass"]:
        raise RuntimeError("Q/DQ values may match, but W8A8/layout deployment graph gate failed")


if __name__ == "__main__":
    main()
