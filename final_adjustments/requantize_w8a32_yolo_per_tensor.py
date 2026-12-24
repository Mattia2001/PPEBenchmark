"""Create a separate W8A32 per-tensor YOLO candidate from a frozen TFLite.

The original model is never edited. Every per-channel INT8 convolution weight
is dequantized and requantized with one symmetric scale; FLOAT32 biases and
all non-weight buffers remain unchanged. This is post-export weight-only PTQ,
not training or a new Ultralytics conversion.
"""

import argparse
import hashlib
import json
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import flatbuffers
import numpy as np
from ai_edge_litert import schema_py_generated as schema
from ai_edge_litert.interpreter import Interpreter


FROZEN = {
    "yolo26n_640": {
        "sha256": "e2e2680dda90940135244afa76d946b39510d96efc3241d7860ef66380483b67",
        "input_shape": (1, 3, 640, 640),
        "output_shape": (1, 9, 8400),
        "operators": 414,
        "convolutions": 102,
    },
}


def sha256(value):
    return hashlib.sha256(bytes(value)).hexdigest()


def run_cpu(model_bytes, shape):
    interpreter = Interpreter(model_content=model_bytes, num_threads=1)
    interpreter.allocate_tensors()
    inputs, outputs = interpreter.get_input_details(), interpreter.get_output_details()
    if len(inputs) != 1 or len(outputs) != 1 or tuple(inputs[0]["shape"]) != shape:
        raise ValueError("Unexpected model I/O")
    value = np.zeros(shape, dtype=np.float32)
    interpreter.set_tensor(inputs[0]["index"], value)
    interpreter.invoke()
    result = interpreter.get_tensor(outputs[0]["index"])
    if not np.isfinite(result).all():
        bad = np.flatnonzero(~np.isfinite(result))
        raise ValueError(f"Non-finite CPU output for {sha256(model_bytes)}: {bad.size} values; first={bad[:8].tolist()}")
    return tuple(outputs[0]["shape"]), result


def build(name: str, source: Path, destination: Path):
    expected = FROZEN[name]
    source_bytes = source.read_bytes()
    if sha256(source_bytes) != expected["sha256"]:
        raise ValueError("Source hash differs from frozen candidate")
    prior_candidate = destination.read_bytes() if destination.exists() else None
    model = schema.ModelT.InitFromObj(schema.Model.GetRootAsModel(source_bytes, 0))
    if len(model.subgraphs) != 1:
        raise ValueError("Expected one subgraph")
    graph = model.subgraphs[0]
    if len(graph.operators) != expected["operators"]:
        raise ValueError("Operator count changed")

    # Ultralytics places some large tensor buffers after the FlatBuffer root.
    # Materialize them before Pack(), which otherwise loses their payloads.
    hydrated_buffers = 0
    original_buffer_hashes = {}
    for buffer_index, buffer in enumerate(model.buffers):
        if buffer.data is None and buffer.size:
            offset, size = int(buffer.offset), int(buffer.size)
            if offset <= 0 or size <= 0 or offset + size > len(source_bytes):
                raise ValueError(f"Invalid external buffer {buffer_index}: {offset}+{size}")
            buffer.data = source_bytes[offset:offset + size]
            buffer.offset = 0
            buffer.size = 0
            hydrated_buffers += 1
        original_buffer_hashes[buffer_index] = sha256(b"" if buffer.data is None else buffer.data)

    control_builder = flatbuffers.Builder(1024)
    control_builder.Finish(model.Pack(control_builder), file_identifier=b"TFL3")
    control_bytes = bytes(control_builder.Output())
    _, original_control_output = run_cpu(source_bytes, expected["input_shape"])
    _, repacked_control_output = run_cpu(control_bytes, expected["input_shape"])
    control_max_abs_error = float(np.max(np.abs(original_control_output - repacked_control_output)))
    if control_max_abs_error > 1e-5:
        raise ValueError(f"Repacked unmodified source is not numerically equivalent: {control_max_abs_error}")

    converted = set()
    bias_buffers = {}
    weight_rmse = []
    kinds = Counter()
    for index, op in enumerate(graph.operators):
        code = model.operatorCodes[op.opcodeIndex].builtinCode
        if code not in (schema.BuiltinOperator.CONV_2D, schema.BuiltinOperator.DEPTHWISE_CONV_2D):
            continue
        kinds["conv" if code == schema.BuiltinOperator.CONV_2D else "depthwise"] += 1
        if len(op.inputs) < 3:
            raise ValueError(f"Convolution {index} lacks weight/bias")
        weight_index, bias_index = int(op.inputs[1]), int(op.inputs[2])
        weight, bias = graph.tensors[weight_index], graph.tensors[bias_index]
        if weight.type != schema.TensorType.INT8 or bias.type != schema.TensorType.FLOAT32:
            raise ValueError(f"Convolution {index} has unexpected weight/bias types")
        bias_buffers[bias.buffer] = sha256(model.buffers[bias.buffer].data)
        if weight_index in converted:
            continue
        q = weight.quantization
        shape = tuple(int(x) for x in weight.shape)
        axis = int(q.quantizedDimension)
        scales = np.asarray(q.scale, dtype=np.float64)
        if len(scales) != shape[axis] or len(scales) <= 1 or len(q.zeroPoint) != len(scales):
            raise ValueError(f"Convolution {index} has unexpected channel scales")
        if any(q.zeroPoint) or not np.isfinite(scales).all() or (scales <= 0).any():
            raise ValueError(f"Convolution {index} has invalid symmetric scales")
        buffer = model.buffers[weight.buffer]
        old = np.frombuffer(bytes(buffer.data), dtype=np.int8)
        if old.size != int(np.prod(shape)):
            raise ValueError(f"Convolution {index} has unexpected weight buffer size")
        old = old.reshape(shape)
        broadcast = [1] * len(shape)
        broadcast[axis] = len(scales)
        dequantized = old.astype(np.float64) * scales.reshape(broadcast)
        new_scale = float(np.max(np.abs(dequantized)) / 127.0)
        if not np.isfinite(new_scale) or new_scale <= 0:
            raise ValueError(f"Convolution {index} has invalid per-tensor scale")
        new = np.clip(np.rint(dequantized / new_scale), -127, 127).astype(np.int8)
        weight_rmse.append(float(np.sqrt(np.mean((dequantized - new * new_scale) ** 2))))
        buffer.data = new.tobytes()
        q.scale = [new_scale]
        q.zeroPoint = [0]
        q.quantizedDimension = 0
        converted.add(weight_index)
    if len(converted) != expected["convolutions"]:
        raise ValueError(f"Converted {len(converted)} weights, expected {expected['convolutions']}")
    if any(sha256(model.buffers[i].data) != digest for i, digest in bias_buffers.items()):
        raise ValueError("Bias buffer changed")

    model.description = b"Diagnostic W8A32 YOLO with per-tensor INT8 convolution weights"
    builder = flatbuffers.Builder(1024)
    builder.Finish(model.Pack(builder), file_identifier=b"TFL3")
    candidate = bytes(builder.Output())
    reloaded = schema.Model.GetRootAsModel(candidate, 0)
    if reloaded.Subgraphs(0).OperatorsLength() != expected["operators"]:
        raise ValueError("Serialized operator count changed")
    for i in converted:
        q = reloaded.Subgraphs(0).Tensors(i).Quantization()
        if q.ScaleLength() != 1 or q.ZeroPointLength() != 1 or q.ZeroPoint(0) != 0:
            raise ValueError(f"Serialized weight {i} is not symmetric per-tensor")
    for i, digest in bias_buffers.items():
        if sha256(reloaded.Buffers(i).DataAsNumpy()) != digest:
            raise ValueError(f"Serialized bias buffer {i} changed")
    changed_buffer_ids = {graph.tensors[i].buffer for i in converted}
    for i, original_hash in original_buffer_hashes.items():
        if i not in changed_buffer_ids and sha256(reloaded.Buffers(i).DataAsNumpy()) != original_hash:
            raise ValueError(f"Unrelated serialized buffer {i} changed")
    source_output_shape, original_result = run_cpu(source_bytes, expected["input_shape"])
    output_shape, candidate_result = run_cpu(candidate, expected["input_shape"])
    if output_shape != source_output_shape or output_shape != expected["output_shape"]:
        raise ValueError("Output shape changed")
    destination.parent.mkdir(parents=True, exist_ok=True)
    if prior_candidate is None:
        destination.write_bytes(candidate)
    elif prior_candidate != candidate:
        raise FileExistsError(f"Existing candidate differs; refusing to overwrite: {destination}")
    report = {
        "purpose": "diagnostic_candidate_not_baseline",
        "method": "post-export W8A32 INT8 weight dequantize/requantize to one symmetric scale per convolution",
        "model": name,
        "source_sha256": expected["sha256"],
        "candidate_sha256": sha256(candidate),
        "candidate_bytes": len(candidate),
        "operators": expected["operators"],
        "converted_weight_tensors": len(converted),
        "hydrated_external_buffers": hydrated_buffers,
        "repacked_unmodified_source_max_abs_error": control_max_abs_error,
        "convolution_kinds": dict(kinds),
        "unchanged_float32_bias_buffers": len(bias_buffers),
        "weight_dequant_rmse_median": float(np.median(weight_rmse)),
        "weight_dequant_rmse_max": float(np.max(weight_rmse)),
        "zero_input_cpu_output_rmse": float(np.sqrt(np.mean((original_result - candidate_result) ** 2))),
        "zero_input_cpu_output_max_abs_delta": float(np.max(np.abs(original_result - candidate_result))),
        "input_shape": list(expected["input_shape"]),
        "output_shape": [int(x) for x in output_shape],
        "cpu_zero_input_smoke": "PASS",
        "held_out_accuracy": "NOT_TESTED",
        "device_placement": "NOT_TESTED",
        "created_utc": datetime.now(timezone.utc).isoformat(),
    }
    manifest = destination.with_suffix(".json")
    if manifest.exists():
        raise FileExistsError(f"Refusing to overwrite existing manifest: {manifest}")
    manifest.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=FROZEN)
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    print(json.dumps(build(args.model, args.source, args.destination), indent=2))
