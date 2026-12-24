"""Extract YOLO26n W8A32 operator 2 without requantizing any tensor.

Run with the frozen PPE PTQ Python environment. The resulting four-tensor
FlatBuffer contains the original Conv2D options, INT8 weight bytes and
per-channel scales, and FLOAT32 bias bytes. It is diagnostic-only.
"""

import argparse
import copy
import hashlib
import json
from pathlib import Path

import flatbuffers
import numpy as np
from ai_edge_litert import schema_py_generated as schema
from ai_edge_litert.interpreter import Interpreter


EXPECTED_SOURCE_SHA256 = "e2e2680dda90940135244afa76d946b39510d96efc3241d7860ef66380483b67"
SOURCE_OPERATOR = 2
SOURCE_TENSORS = (246, 236, 120, 247)  # activation, weight, bias, output


def digest(data):
    return hashlib.sha256(data).hexdigest()


def extract(source: Path, destination: Path):
    source_bytes = source.read_bytes()
    if digest(source_bytes) != EXPECTED_SOURCE_SHA256:
        raise ValueError("Source is not the frozen W8A32 artifact")
    root = schema.Model.GetRootAsModel(source_bytes, 0)
    model = schema.ModelT.InitFromObj(root)
    if len(model.subgraphs) != 1:
        raise ValueError("Expected one subgraph")
    subgraph = model.subgraphs[0]
    original = subgraph.operators[SOURCE_OPERATOR]
    if list(original.inputs) != list(SOURCE_TENSORS[:3]) or list(original.outputs) != [SOURCE_TENSORS[3]]:
        raise ValueError("Operator 2 no longer has the audited tensors")
    if root.OperatorCodes(original.opcodeIndex).BuiltinCode() != schema.BuiltinOperator.CONV_2D:
        raise ValueError("Operator 2 is not CONV_2D")
    chosen = [copy.deepcopy(subgraph.tensors[i]) for i in SOURCE_TENSORS]
    if [t.type for t in chosen] != [schema.TensorType.FLOAT32, schema.TensorType.INT8,
                                     schema.TensorType.FLOAT32, schema.TensorType.FLOAT32]:
        raise ValueError("Unexpected source tensor types")
    if len(chosen[1].quantization.scale) != 16 or chosen[1].quantization.quantizedDimension != 0:
        raise ValueError("Unexpected weight quantization")

    buffer_ids = [int(t.buffer) for t in chosen]
    unique_buffer_ids = list(dict.fromkeys(buffer_ids))
    buffer_map = {old: new for new, old in enumerate(unique_buffer_ids)}
    old_buffers = model.buffers
    model.buffers = [copy.deepcopy(old_buffers[i]) for i in unique_buffer_ids]
    for tensor, old_id in zip(chosen, buffer_ids):
        tensor.buffer = buffer_map[old_id]
    op = copy.deepcopy(original)
    op.opcodeIndex = 0
    op.inputs = [0, 1, 2]
    op.outputs = [3]
    model.operatorCodes = [copy.deepcopy(model.operatorCodes[original.opcodeIndex])]
    subgraph.tensors = chosen
    subgraph.inputs = [0]
    subgraph.outputs = [3]
    subgraph.operators = [op]
    model.subgraphs = [subgraph]
    model.signatureDefs = []
    model.metadata = []
    model.metadataBuffer = []
    model.description = b"Diagnostic: original W8A32 first Conv2D only"

    builder = flatbuffers.Builder(1024)
    builder.Finish(model.Pack(builder), file_identifier=b"TFL3")
    candidate = bytes(builder.Output())
    interpreter = Interpreter(model_content=candidate, num_threads=1)
    interpreter.allocate_tensors()
    inputs, outputs = interpreter.get_input_details(), interpreter.get_output_details()
    if len(inputs) != 1 or len(outputs) != 1:
        raise ValueError("Minimal model I/O mismatch")
    input_shape = tuple(int(x) for x in inputs[0]["shape"])
    output_shape = tuple(int(x) for x in outputs[0]["shape"])
    if input_shape != (1, 642, 642, 3) or output_shape != (1, 320, 320, 16):
        raise ValueError(f"Unexpected shapes: {input_shape} -> {output_shape}")
    interpreter.set_tensor(inputs[0]["index"], np.zeros(input_shape, dtype=np.float32))
    interpreter.invoke()
    if not np.isfinite(interpreter.get_tensor(outputs[0]["index"])).all():
        raise ValueError("Non-finite CPU output")
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_bytes(candidate)
    return {
        "purpose": "diagnostic_not_baseline",
        "source_sha256": EXPECTED_SOURCE_SHA256,
        "source_operator_index": SOURCE_OPERATOR,
        "source_tensor_indices": list(SOURCE_TENSORS),
        "model_sha256": digest(candidate),
        "model_bytes": len(candidate),
        "input_shape": list(input_shape),
        "output_shape": list(output_shape),
        "weight_scales": len(chosen[1].quantization.scale),
        "weight_axis": int(chosen[1].quantization.quantizedDimension),
        "cpu_zero_input_smoke": "PASS",
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    print(json.dumps(extract(args.source, args.destination), indent=2))
