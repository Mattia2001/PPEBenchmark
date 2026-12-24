"""Read-only quantization audit for the frozen YOLO26n-640 QAT ONNX graph."""

from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

import onnx
from onnx import numpy_helper


EXPECTED_SHA256 = "1d1999c074defb596721f3b6c0b9a6aa72f1ab53199a9e6441257ae4e4750777"


def audit(path: Path) -> dict:
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != EXPECTED_SHA256:
        raise ValueError(f"Unexpected ONNX SHA-256: {digest}")

    graph = onnx.load(str(path), load_external_data=False).graph
    constants = {tensor.name: numpy_helper.to_array(tensor) for tensor in graph.initializer}
    for node in graph.node:
        if node.op_type == "Constant":
            for attr in node.attribute:
                if attr.name == "value":
                    constants[node.output[0]] = numpy_helper.to_array(attr.t)

    producers = {output: node for node in graph.node for output in node.output}

    def scale_size(node: onnx.NodeProto) -> int | None:
        if len(node.input) < 2 or node.input[1] not in constants:
            return None
        return int(constants[node.input[1]].size)

    quantizers = [node for node in graph.node if node.op_type in {"QuantizeLinear", "DequantizeLinear"}]
    qdq_histogram = Counter((node.op_type, scale_size(node)) for node in quantizers)
    convolutions = [node for node in graph.node if node.op_type == "Conv"]
    conv_weight_granularity = Counter()
    conv_details = []
    for conv in convolutions:
        producer = producers.get(conv.input[1]) if len(conv.input) > 1 else None
        size = scale_size(producer) if producer is not None and producer.op_type == "DequantizeLinear" else None
        if size is not None:
            label = "per_tensor" if size == 1 else "per_channel"
        elif len(conv.input) > 1 and conv.input[1] in constants:
            label = "float_constant"
        else:
            label = "indirect_or_unknown"
        conv_weight_granularity[label] += 1
        conv_details.append({"name": conv.name, "weight_scale_count": size, "granularity": label})

    return {
        "sha256": digest,
        "operator_counts": dict(Counter(node.op_type for node in graph.node)),
        "qdq_scale_histogram": {f"{op}:{size}": count for (op, size), count in sorted(qdq_histogram.items(), key=str)},
        "conv_weight_granularity": dict(conv_weight_granularity),
        "conv_details": conv_details,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("onnx", type=Path)
    args = parser.parse_args()
    print(json.dumps(audit(args.onnx), indent=2))
