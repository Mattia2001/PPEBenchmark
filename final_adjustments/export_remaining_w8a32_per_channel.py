"""Export the two missing default (per-channel) W8A32 CPU candidates.

Run in the frozen WSL PPE PTQ venv. The existing YOLO26n 640 per-channel
artifact is left untouched. Generated artifacts are not automatically promoted.
"""

import argparse
import hashlib
import importlib.metadata
import json
import shutil
import tempfile
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from ai_edge_litert import schema_py_generated as schema
from ai_edge_litert.interpreter import Interpreter
from ai_edge_quantizer import qtyping, recipe
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]
CONFIG = {
    "yolo11n_640": ("sh17_pictor_construction_v2_yolo11n_v1_fastio", 640,
        "c4bf2e082a0d5db17e87cca9f2529ffe5902fa81c24af46d755859d254acaaa0"),
    "yolo26n_960": ("sh17_pictor_construction_v2_yolo26n_960_v1_fastio", 960,
        "1d2aa9e26452c7413c279a018f050ef291f42b8d67dd60defc48161dc9a8b540"),
}
VERSIONS = {p: importlib.metadata.version(p) for p in
            ("ultralytics", "ai-edge-litert", "litert-torch", "ai-edge-quantizer")}
assert VERSIONS == {"ultralytics": "8.4.112", "ai-edge-litert": "2.1.5",
                    "litert-torch": "0.9.1", "ai-edge-quantizer": "0.7.0"}, VERSIONS


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def audit(path, size):
    graph_bytes = path.read_bytes()
    model = schema.Model.GetRootAsModel(graph_bytes, 0)
    graph = model.Subgraphs(0)
    conv = 0
    channels = []
    for i in range(graph.OperatorsLength()):
        op = graph.Operators(i)
        code = model.OperatorCodes(op.OpcodeIndex()).BuiltinCode()
        if code not in (schema.BuiltinOperator.CONV_2D, schema.BuiltinOperator.DEPTHWISE_CONV_2D):
            continue
        weight = graph.Tensors(op.Inputs(1))
        bias = graph.Tensors(op.Inputs(2))
        scale_count = weight.Quantization().ScaleLength()
        if weight.Type() != schema.TensorType.INT8 or bias.Type() != schema.TensorType.FLOAT32 or scale_count < 1:
            raise ValueError(f"Conv {i}: weight type={weight.Type()}, scales={scale_count}, bias type={bias.Type()}")
        channels.append(scale_count)
        conv += 1
    if conv < 20:
        raise ValueError("Unexpectedly few convolutions")
    interpreter = Interpreter(model_path=str(path), num_threads=1)
    interpreter.allocate_tensors()
    inp = interpreter.get_input_details()[0]
    out = interpreter.get_output_details()[0]
    positions = sum((size // stride) ** 2 for stride in (8, 16, 32))
    if (list(inp["shape"]) != [1, 3, size, size] or
            list(out["shape"]) != [1, 9, positions] or
            inp["dtype"] != np.float32 or out["dtype"] != np.float32):
        raise ValueError("Unexpected model I/O contract")
    finite = {}
    shape = (1, 3, size, size)
    for name, values in (("zero", np.zeros(shape, dtype=np.float32)),
                         ("gradient", ((np.arange(np.prod(shape), dtype=np.int64) * 37 + 17) % 256)
                          .astype(np.float32).reshape(shape) / 255.0)):
        interpreter.set_tensor(inp["index"], values)
        interpreter.invoke()
        result = interpreter.get_tensor(out["index"])
        finite[name] = {"finite": bool(np.isfinite(result).all()),
                        "nonfinite_count": int(np.count_nonzero(~np.isfinite(result)))}
    return {"operators": graph.OperatorsLength(), "convolutions": conv,
            "weight_scales_min": min(channels), "weight_scales_max": max(channels),
            "external_io": "FP32", "finite_checks": finite}


def main(name):
    run, size, checkpoint_hash = CONFIG[name]
    source = ROOT / "experiments" / run / "weights/best.pt"
    if not source.is_file() or sha256(source) != checkpoint_hash:
        raise ValueError("Checkpoint missing or SHA-256 mismatch")
    default_recipe = recipe.dynamic_wi8_afp32()
    if default_recipe[0]["op_config"]["weight_tensor_config"]["granularity"] != qtyping.QuantGranularity.CHANNELWISE:
        raise ValueError("Installed quantizer does not default to per-channel")
    destination = ROOT / "models/android/ptq_w8a32_per_channel_v1" / name / f"{name}_w8a32_per_channel.tflite"
    if destination.exists() or destination.with_suffix(".json").exists():
        raise FileExistsError("Artifact already exists; refusing to overwrite")
    work = Path(tempfile.gettempdir()) / f"ppe_w8a32_per_channel_{name}_v1"
    work.mkdir(parents=True, exist_ok=True)
    checkpoint = work / "best.pt"
    shutil.copy2(source, checkpoint)
    args = dict(format="litert", imgsz=size, batch=1, device="cpu", nms=False,
                end2end=False, quantize="w8a32")
    exported = Path(YOLO(str(checkpoint)).export(**args))
    graph = audit(exported, size)
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(exported, destination)
    report = {"schema_version": 1, "purpose": "CPU_W8A32_CANDIDATE",
              "method": "ai-edge-quantizer dynamic_wi8_afp32 default CHANNELWISE weights",
              "model": name, "source_checkpoint_sha256": checkpoint_hash,
              "artifact": str(destination), "artifact_sha256": sha256(destination),
              "artifact_bytes": destination.stat().st_size, "export_args": args,
              "graph_audit": graph, "environment": VERSIONS,
              "held_out_accuracy": "NOT_TESTED", "created_utc": datetime.now(timezone.utc).isoformat(),
              "deployment_status": "CANDIDATE_NOT_PROMOTED"}
    destination.with_suffix(".json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("model", choices=CONFIG)
    main(parser.parse_args().model)
