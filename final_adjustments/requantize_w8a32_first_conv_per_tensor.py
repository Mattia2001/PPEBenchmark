"""Diagnostic only: replace per-channel INT8 Conv2D weights with per-tensor INT8.

All non-weight tensors and Conv2D options are copied from the frozen one-op
artifact. Weight bytes must be requantized because their old channel-specific
scales cannot be represented by one scale without changing numeric values.
"""

import argparse
import hashlib
import json
from pathlib import Path

import flatbuffers
import numpy as np
from ai_edge_litert import schema_py_generated as schema
from ai_edge_litert.interpreter import Interpreter


EXPECTED_SOURCE_SHA256 = "cef74fbb1a74c7800ddf5e440f4235cc12b29b492f29c51bed4f4997a8b55003"


def sha256(data):
    return hashlib.sha256(bytes(data)).hexdigest()


def run_cpu(model_bytes, values):
    interpreter = Interpreter(model_content=model_bytes, num_threads=1)
    interpreter.allocate_tensors()
    input_info = interpreter.get_input_details()[0]
    output_info = interpreter.get_output_details()[0]
    interpreter.set_tensor(input_info["index"], values)
    interpreter.invoke()
    result = interpreter.get_tensor(output_info["index"])
    if not np.isfinite(result).all():
        raise ValueError("Non-finite CPU output")
    return result


def generate(source: Path, destination: Path):
    original_bytes = source.read_bytes()
    if sha256(original_bytes) != EXPECTED_SOURCE_SHA256:
        raise ValueError("Source is not the audited single-Conv2D artifact")
    model = schema.ModelT.InitFromObj(schema.Model.GetRootAsModel(original_bytes, 0))
    graph = model.subgraphs[0]
    if len(graph.operators) != 1 or list(graph.operators[0].inputs) != [0, 1, 2]:
        raise ValueError("Unexpected graph")
    weight = graph.tensors[1]
    bias = graph.tensors[2]
    if weight.type != schema.TensorType.INT8 or bias.type != schema.TensorType.FLOAT32:
        raise ValueError("Unexpected weight/bias types")
    shape = tuple(int(x) for x in weight.shape)
    if shape != (16, 3, 3, 3) or len(weight.quantization.scale) != 16:
        raise ValueError("Unexpected per-channel weights")
    old_buffer = model.buffers[weight.buffer]
    original_weight_bytes = bytes(old_buffer.data)
    original_bias_bytes = bytes(model.buffers[bias.buffer].data)
    q_old = np.frombuffer(original_weight_bytes, dtype=np.int8).reshape(shape)
    old_scales = np.asarray(weight.quantization.scale, dtype=np.float64)
    if len(weight.quantization.zeroPoint) != 16 or any(weight.quantization.zeroPoint):
        raise ValueError("Expected symmetric per-channel weights")
    dequantized = q_old.astype(np.float64) * old_scales[:, None, None, None]
    new_scale = float(np.max(np.abs(dequantized)) / 127.0)
    if not np.isfinite(new_scale) or new_scale <= 0:
        raise ValueError("Invalid per-tensor scale")
    q_new = np.clip(np.rint(dequantized / new_scale), -127, 127).astype(np.int8)
    old_buffer.data = q_new.tobytes()
    weight.quantization.scale = [new_scale]
    weight.quantization.zeroPoint = [0]
    weight.quantization.quantizedDimension = 0
    model.description = b"Diagnostic: W8A32 first Conv2D per-tensor INT8 weights"

    builder = flatbuffers.Builder(1024)
    builder.Finish(model.Pack(builder), file_identifier=b"TFL3")
    candidate = bytes(builder.Output())
    checked = schema.Model.GetRootAsModel(candidate, 0)
    checked_graph = checked.Subgraphs(0)
    checked_weight = checked_graph.Tensors(1)
    checked_bias = checked_graph.Tensors(2)
    if (checked_graph.OperatorsLength() != 1 or checked_weight.Quantization().ScaleLength() != 1
            or checked_bias.Type() != schema.TensorType.FLOAT32
            or bytes(checked.Buffers(checked_bias.Buffer()).DataAsNumpy()) != original_bias_bytes):
        raise ValueError("Serialized structure changed unexpectedly")

    values = np.fromiter((((i * 37 + 17) % 256) / 255.0 for i in range(642 * 642 * 3)),
                         dtype=np.float32).reshape(1, 642, 642, 3)
    expected = run_cpu(original_bytes, values)
    actual = run_cpu(candidate, values)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_bytes(candidate)
    return {
        "purpose": "diagnostic_not_baseline",
        "source_sha256": EXPECTED_SOURCE_SHA256,
        "candidate_sha256": sha256(candidate),
        "candidate_bytes": len(candidate),
        "operator_count": checked_graph.OperatorsLength(),
        "weight_type": "INT8",
        "weight_scale_count": checked_weight.Quantization().ScaleLength(),
        "weight_scale": new_scale,
        "weight_original_sha256": sha256(original_weight_bytes),
        "weight_requantized_sha256": sha256(q_new.tobytes()),
        "bias_unchanged_sha256": sha256(original_bias_bytes),
        "weight_dequant_rmse": float(np.sqrt(np.mean((dequantized - q_new.astype(np.float64) * new_scale) ** 2))),
        "cpu_output_max_abs_delta": float(np.max(np.abs(expected - actual))),
        "cpu_output_rmse": float(np.sqrt(np.mean((expected - actual) ** 2))),
        "cpu_smoke": "PASS",
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    print(json.dumps(generate(args.source, args.destination), indent=2))
