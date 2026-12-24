"""Read-only FlatBuffer audit for LiteRT PTQ candidates (no TensorFlow required).

Run with the Python environment used for PTQ, which provides ai_edge_litert.
The report describes the serialized graph, not MediaTek's internal lowered graph.
"""

import argparse
import json
import math
from collections import Counter
from pathlib import Path

from ai_edge_litert import schema_py_generated as schema


def enum_name(enum_class, value):
    return next(
        (key for key, item in vars(enum_class).items() if key.isupper() and item == value),
        str(value),
    )


def tensor_info(subgraph, index):
    if index < 0:
        return None
    tensor = subgraph.Tensors(index)
    quant = tensor.Quantization()
    return {
        "index": index,
        "name": (tensor.Name() or b"").decode("utf-8", errors="replace"),
        "type": enum_name(schema.TensorType, tensor.Type()),
        "shape": [int(tensor.Shape(i)) for i in range(tensor.ShapeLength())],
        "quantization": None if quant is None else {
            "scale_count": quant.ScaleLength(),
            "zero_point_count": quant.ZeroPointLength(),
            "quantized_dimension": quant.QuantizedDimension(),
            "scale_sample": [float(quant.Scale(i)) for i in range(min(4, quant.ScaleLength()))],
            "zero_point_sample": [int(quant.ZeroPoint(i)) for i in range(min(4, quant.ZeroPointLength()))],
        },
    }


def inspect(path):
    data = path.read_bytes()
    model = schema.Model.GetRootAsModel(data, 0)
    subgraph = model.Subgraphs(0)
    codes = model.OperatorCodesLength()
    result = {
        "path": str(path),
        "model_version": model.Version(),
        "subgraphs": model.SubgraphsLength(),
        "operators": subgraph.OperatorsLength(),
        "tensors": subgraph.TensorsLength(),
        "operator_types": {},
        "conv_bias_types": {},
        "conv_weight_granularity": {},
        "static_int8_conv_checks": {"checked": 0, "failures": []},
        "first_operators": [],
        "first_convolution_examples": [],
        "quantized_tensors": {"per_tensor": 0, "per_channel": 0, "unquantized": 0},
    }
    op_counts = Counter()
    bias_counts = Counter()
    granularity_counts = Counter()
    for index in range(subgraph.TensorsLength()):
        q = subgraph.Tensors(index).Quantization()
        key = "unquantized" if q is None or q.ScaleLength() == 0 else (
            "per_tensor" if q.ScaleLength() == 1 else "per_channel"
        )
        result["quantized_tensors"][key] += 1
    for index in range(subgraph.OperatorsLength()):
        op = subgraph.Operators(index)
        opcode_index = op.OpcodeIndex()
        if opcode_index >= codes:
            raise ValueError(f"Operator {index} has invalid opcode index {opcode_index}")
        opcode = model.OperatorCodes(opcode_index)
        builtin = enum_name(schema.BuiltinOperator, opcode.BuiltinCode())
        if builtin == "CUSTOM":
            builtin = f"CUSTOM:{(opcode.CustomCode() or b'').decode(errors='replace')}"
        op_counts[builtin] += 1
        inputs = [tensor_info(subgraph, op.Inputs(i)) for i in range(op.InputsLength())]
        outputs = [tensor_info(subgraph, op.Outputs(i)) for i in range(op.OutputsLength())]
        record = {"index": index, "operator": builtin, "inputs": inputs, "outputs": outputs}
        if index < 8:
            result["first_operators"].append(record)
        if builtin in ("CONV_2D", "DEPTHWISE_CONV_2D"):
            bias = inputs[2] if len(inputs) > 2 else None
            weight = inputs[1] if len(inputs) > 1 else None
            bias_counts["NONE" if bias is None else bias["type"]] += 1
            scale_count = (weight or {}).get("quantization") or {}
            count = scale_count.get("scale_count", 0)
            granularity_counts["none" if count == 0 else "per_tensor" if count == 1 else "per_channel"] += 1
            if len(result["first_convolution_examples"]) < 6:
                result["first_convolution_examples"].append(record)
            if bias is not None and bias["type"] == "INT32" and weight is not None:
                checks = result["static_int8_conv_checks"]
                checks["checked"] += 1
                input_tensor = subgraph.Tensors(op.Inputs(0))
                weight_tensor = subgraph.Tensors(op.Inputs(1))
                bias_tensor = subgraph.Tensors(op.Inputs(2))
                aq = input_tensor.Quantization()
                wq = weight_tensor.Quantization()
                bq = bias_tensor.Quantization()
                failures = []
                if inputs[0]["type"] != "INT8" or weight["type"] != "INT8":
                    failures.append("non-INT8 activation or weight")
                if aq is None or wq is None or bq is None or aq.ScaleLength() != 1:
                    failures.append("missing/invalid quantization parameters")
                else:
                    channels = weight["shape"][0] if builtin == "CONV_2D" else weight["shape"][3]
                    required_dimension = 0 if builtin == "CONV_2D" else 3
                    if wq.ScaleLength() != channels or bq.ScaleLength() != channels:
                        failures.append("weight/bias scale count differs from channel count")
                    # Bias is a 1-D tensor indexed by output channel, even when
                    # depthwise weights use axis 3 for their channel scales.
                    if wq.QuantizedDimension() != required_dimension or bq.QuantizedDimension() != 0:
                        failures.append("unexpected quantized dimension")
                    if any(wq.ZeroPoint(j) != 0 for j in range(wq.ZeroPointLength())):
                        failures.append("nonzero weight zero point")
                    if any(bq.ZeroPoint(j) != 0 for j in range(bq.ZeroPointLength())):
                        failures.append("nonzero bias zero point")
                    for j in range(min(wq.ScaleLength(), bq.ScaleLength())):
                        if not math.isclose(bq.Scale(j), aq.Scale(0) * wq.Scale(j), rel_tol=1e-5, abs_tol=1e-8):
                            failures.append("bias scale != activation scale * weight scale")
                            break
                if failures:
                    checks["failures"].append({"operator_index": index, "problems": failures})
    result["operator_types"] = dict(op_counts.most_common())
    result["conv_bias_types"] = dict(bias_counts)
    result["conv_weight_granularity"] = dict(granularity_counts)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("models", nargs="+", type=Path)
    args = parser.parse_args()
    print(json.dumps([inspect(path) for path in args.models], indent=2))
