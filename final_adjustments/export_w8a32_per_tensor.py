"""Export a separate W8A32 per-tensor LiteRT candidate using the pinned PTQ venv.

Unlike FlatBuffer-level requantization, this applies the official dynamic
quantizer to the FP32 export and changes only its weight granularity recipe.
No dataset calibration is required by this W8A32 scheme.
"""

import hashlib
import importlib.metadata
import json
import os
import shutil
import tempfile
import argparse
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

os.environ["YOLO_AUTOINSTALL"] = "False"
import numpy as np
from ai_edge_litert import schema_py_generated as schema
from ai_edge_litert.interpreter import Interpreter
from ai_edge_quantizer import qtyping, recipe, recipe_manager
from ultralytics import YOLO


ROOT = Path(__file__).resolve().parents[1]
MODELS = {
    "yolo26n_640": dict(run="sh17_pictor_construction_v2_yolo26n_v1_fastio", size=640,
                       checkpoint_sha256="bb72e4f702a68b4802507df7614d59fd7542a53aa74cb1e38ba2d2b2547171c6"),
    "yolo11n_640": dict(run="sh17_pictor_construction_v2_yolo11n_v1_fastio", size=640,
                       checkpoint_sha256="c4bf2e082a0d5db17e87cca9f2529ffe5902fa81c24af46d755859d254acaaa0"),
    "yolo26n_960": dict(run="sh17_pictor_construction_v2_yolo26n_960_v1_fastio", size=960,
                       checkpoint_sha256="1d2aa9e26452c7413c279a018f050ef291f42b8d67dd60defc48161dc9a8b540"),
}
VERSIONS = {name: importlib.metadata.version(name) for name in
            ("ultralytics", "ai-edge-litert", "litert-torch", "ai-edge-quantizer")}
assert VERSIONS == {"ultralytics": "8.4.112", "ai-edge-litert": "2.1.5",
                    "litert-torch": "0.9.1", "ai-edge-quantizer": "0.7.0"}, VERSIONS


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def dynamic_per_tensor_recipe():
    manager = recipe_manager.RecipeManager()
    manager.add_dynamic_config(regex=".*", operation_name=qtyping.TFLOperationName.ALL_SUPPORTED,
                               num_bits=8, granularity=qtyping.QuantGranularity.TENSORWISE)
    value = manager.get_quantization_recipe()
    if value[0]["op_config"]["weight_tensor_config"]["granularity"] != qtyping.QuantGranularity.TENSORWISE:
        raise ValueError("Per-tensor recipe was not applied")
    return value


@contextmanager
def recipe_override():
    original = recipe.dynamic_wi8_afp32
    recipe.dynamic_wi8_afp32 = dynamic_per_tensor_recipe
    try:
        yield
    finally:
        recipe.dynamic_wi8_afp32 = original


def audit(path, size):
    raw = path.read_bytes()
    model = schema.Model.GetRootAsModel(raw, 0)
    graph = model.Subgraphs(0)
    if graph.OperatorsLength() < 100:
        raise ValueError("Unexpectedly small graph")
    count = 0
    for i in range(graph.OperatorsLength()):
        op = graph.Operators(i)
        kind = model.OperatorCodes(op.OpcodeIndex()).BuiltinCode()
        if kind not in (schema.BuiltinOperator.CONV_2D, schema.BuiltinOperator.DEPTHWISE_CONV_2D):
            continue
        weight = graph.Tensors(op.Inputs(1))
        bias = graph.Tensors(op.Inputs(2))
        if (weight.Type() != schema.TensorType.INT8 or bias.Type() != schema.TensorType.FLOAT32
                or weight.Quantization().ScaleLength() != 1):
            raise ValueError(f"Convolution {i} is not INT8 per-tensor + FLOAT32 bias")
        count += 1
    if count < 20:
        raise ValueError(f"Unexpectedly few quantized convolutions: {count}")
    interpreter = Interpreter(model_path=str(path), num_threads=1)
    interpreter.allocate_tensors()
    inputs, outputs = interpreter.get_input_details(), interpreter.get_output_details()
    positions = (size // 8) ** 2 + (size // 16) ** 2 + (size // 32) ** 2
    if (len(inputs) != 1 or len(outputs) != 1 or tuple(inputs[0]["shape"]) != (1, 3, size, size)
            or tuple(outputs[0]["shape"]) != (1, 9, positions)
            or inputs[0]["dtype"] != np.float32 or outputs[0]["dtype"] != np.float32):
        raise ValueError("I/O contract changed")
    finite_checks = {}
    shape = (1, 3, size, size)
    for name, values in (("zero", np.zeros(shape, dtype=np.float32)),
                         ("gradient", ((np.arange(np.prod(shape), dtype=np.int64) * 37 + 17) % 256)
                          .astype(np.float32).reshape(shape) / 255.0)):
        interpreter.set_tensor(inputs[0]["index"], values)
        interpreter.invoke()
        result = interpreter.get_tensor(outputs[0]["index"])
        finite_checks[name] = dict(finite=bool(np.isfinite(result).all()),
                                   nonfinite_count=int(np.count_nonzero(~np.isfinite(result))))
    return dict(operators=graph.OperatorsLength(), convolutions=count, input_shape=list(shape),
                output_shape=[1, 9, positions], external_io="FP32", finite_checks=finite_checks)


def main(name):
    config = MODELS[name]
    checkpoint = ROOT / "experiments" / config["run"] / "weights/best.pt"
    destination = ROOT / "models/android/ptq_w8a32_per_tensor_export_v1" / name / f"{name}_w8a32_per_tensor.tflite"
    if not checkpoint.is_file() or sha256(checkpoint) != config["checkpoint_sha256"]:
        raise ValueError("Checkpoint missing or hash mismatch")
    if destination.exists() or destination.with_suffix(".json").exists():
        raise FileExistsError("Candidate already exists; inspect rather than overwrite")
    work = Path(tempfile.gettempdir()) / f"ppe_w8a32_per_tensor_official_{name}_v1"
    work.mkdir(parents=True, exist_ok=True)
    local_checkpoint = work / "best.pt"
    shutil.copy2(checkpoint, local_checkpoint)
    if sha256(local_checkpoint) != config["checkpoint_sha256"]:
        raise ValueError("Checkpoint copy mismatch")
    args = dict(format="litert", imgsz=config["size"], batch=1, device="cpu", nms=False,
                end2end=False, quantize="w8a32")
    with recipe_override():
        exported = Path(YOLO(str(local_checkpoint)).export(**args))
    if recipe.dynamic_wi8_afp32()[0]["op_config"]["weight_tensor_config"]["granularity"] != qtyping.QuantGranularity.CHANNELWISE:
        raise ValueError("Global recipe was not restored")
    graph_audit = audit(exported, config["size"])
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(exported, destination)
    report = dict(schema_version=1, purpose="diagnostic_candidate_not_baseline",
                  method="ai-edge-quantizer dynamic_wi8_afp32 with TENSORWISE weight granularity",
                  model=name, source_checkpoint_sha256=config["checkpoint_sha256"],
                  artifact=str(destination), artifact_sha256=sha256(destination),
                  artifact_bytes=destination.stat().st_size, export_args=args,
                  graph_audit=graph_audit, environment=VERSIONS,
                  held_out_accuracy="NOT_TESTED", device_placement="NOT_TESTED",
                  created_utc=datetime.now(timezone.utc).isoformat(),
                  deployment_status=("CANDIDATE_NOT_PROMOTED" if all(
                      value["finite"] for value in graph_audit["finite_checks"].values())
                      else "BLOCKED_NONFINITE_OUTPUT"))
    destination.with_suffix(".json").write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=MODELS)
    main(parser.parse_args().model)
