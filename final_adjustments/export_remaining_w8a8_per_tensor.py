"""Frozen local PTQ for the remaining two mobile models (WSL pinned venv)."""

import argparse
import hashlib
import importlib.metadata
import json
import os
import shutil
import tarfile
import tempfile
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

os.environ["YOLO_AUTOINSTALL"] = "False"
import numpy as np
import yaml
from ai_edge_litert.interpreter import Interpreter
from ai_edge_quantizer import qtyping, recipe, recipe_manager
from ultralytics import YOLO


ROOT = Path(__file__).resolve().parents[1]
CLASSES = {0: "person", 1: "helmet", 2: "safety_vest", 3: "gloves", 4: "safety_boots"}
VERSIONS = {name: importlib.metadata.version(name) for name in
            ("ultralytics", "ai-edge-litert", "litert-torch", "ai-edge-quantizer")}
assert VERSIONS == {"ultralytics": "8.4.112", "ai-edge-litert": "2.1.5",
                    "litert-torch": "0.9.1", "ai-edge-quantizer": "0.7.0"}, VERSIONS

MODELS = {
    "yolo11n_640": dict(size=640, run="sh17_pictor_construction_v2_yolo11n_v1_fastio",
        archive="dataset_v2/datasets/sh17_pictor_construction_v2_640_v1.tar.gz",
        fp32="final_adjustments/YOLO11n dataset v2/yolo11n_sh17_pictor_construction_v2_640_best_fp32/yolo11n_sh17_pictor_construction_v2_640_best_fp32.tflite"),
    "yolo26n_960": dict(size=960, run="sh17_pictor_construction_v2_yolo26n_960_v1_fastio",
        archive="final_adjustments/datasets/sh17_pictor_construction_v2_960_v1.tar.gz",
        fp32="final_adjustments/input_960_no_oversampling/yolo26n_sh17_pictor_construction_v2_960_best_fp32/yolo26n_sh17_pictor_construction_v2_960_best_fp32.tflite"),
}


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def save_json(path, value):
    temporary = path.with_suffix(path.suffix + ".incomplete")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf-8")
    temporary.replace(path)


def per_tensor_recipe():
    manager = recipe_manager.RecipeManager()
    manager.add_static_config(regex=".*", operation_name=qtyping.TFLOperationName.ALL_SUPPORTED,
                              activation_num_bits=8, weight_num_bits=8,
                              weight_granularity=qtyping.QuantGranularity.TENSORWISE)
    value = manager.get_quantization_recipe()
    config = value[0]["op_config"]
    assert config["weight_tensor_config"]["granularity"] == qtyping.QuantGranularity.TENSORWISE
    assert config["activation_tensor_config"]["granularity"] == qtyping.QuantGranularity.TENSORWISE
    return value


@contextmanager
def recipe_override():
    original = recipe.static_wi8_ai8
    recipe.static_wi8_ai8 = per_tensor_recipe
    try:
        yield
    finally:
        recipe.static_wi8_ai8 = original


def audit(path, size):
    interpreter = Interpreter(model_path=str(path), num_threads=2)
    interpreter.allocate_tensors()
    inputs, outputs = interpreter.get_input_details(), interpreter.get_output_details()
    assert len(inputs) == len(outputs) == 1
    assert tuple(inputs[0]["shape"]) == (1, 3, size, size) and inputs[0]["dtype"] == np.float32
    assert tuple(outputs[0]["shape"]) == (1, 9, (size // 8) ** 2 + (size // 16) ** 2 + (size // 32) ** 2)
    assert outputs[0]["dtype"] == np.float32
    details = {int(t["index"]): t for t in interpreter.get_tensor_details()}
    convolutions = []
    for op in interpreter._get_ops_details():
        if op["op_name"] not in ("CONV_2D", "DEPTHWISE_CONV_2D"):
            continue
        indices = [int(i) for i in op["inputs"]]
        assert len(indices) >= 3 and all(i >= 0 for i in indices[:3])
        activation, weight, bias = (details[i] for i in indices[:3])
        assert activation["dtype"] == weight["dtype"] == np.int8 and bias["dtype"] == np.int32
        scales = [len(t["quantization_parameters"]["scales"]) for t in (activation, weight, bias)]
        assert scales[0] > 0 and scales[1:] == [1, 1], (op["op_name"], scales)
        convolutions.append(op["op_name"])
    assert convolutions, "No integer convolutions"
    output_indices = {int(i) for op in interpreter._get_ops_details() for i in op["outputs"] if int(i) >= 0}
    int8_outputs = sum(t["dtype"] == np.int8 and i in output_indices for i, t in details.items())
    assert int8_outputs > 0
    interpreter.set_tensor(inputs[0]["index"], np.zeros((1, 3, size, size), dtype=np.float32))
    interpreter.invoke()
    assert np.isfinite(interpreter.get_tensor(outputs[0]["index"])).all()
    return dict(convolutions=len(convolutions), int8_operator_outputs=int8_outputs,
                input_shape=inputs[0]["shape"].tolist(), output_shape=outputs[0]["shape"].tolist(),
                external_io="FP32", zero_input_finite=True)


def run(model_name):
    config = MODELS[model_name]
    size = config["size"]
    checkpoint = ROOT / "experiments" / config["run"] / "weights/best.pt"
    archive = ROOT / config["archive"]
    fp32 = ROOT / config["fp32"]
    metadata = json.loads(fp32.with_suffix(".json").read_text(encoding="utf-8"))
    for path in (checkpoint, archive, fp32):
        assert path.is_file(), path
    assert sha256(checkpoint) == metadata["source"]["checkpoint_sha256"]
    assert sha256(archive) == metadata["source"]["dataset_archive_sha256"]
    assert sha256(fp32) == metadata["artifact"]["sha256"]
    assert {int(k): v for k, v in metadata["model"]["classes"].items()} == CLASSES
    assert {int(k): v for k, v in YOLO(str(checkpoint)).names.items()} == CLASSES

    out = ROOT / "models/android/ptq_per_tensor_v1" / model_name
    out.mkdir(parents=True, exist_ok=True)
    candidate = out / f"{model_name}_w8a8_per_tensor.tflite"
    manifest = out / "export_manifest.json"
    if candidate.exists() or manifest.exists():
        assert candidate.is_file() and manifest.is_file(), "Partial prior export; inspect before rerun"
        prior = json.loads(manifest.read_text(encoding="utf-8"))
        assert prior["artifact_sha256"] == sha256(candidate)
        print(model_name, "immutable candidate already present", prior["artifact_sha256"], flush=True)
        return

    work = Path(tempfile.gettempdir()) / f"ppe_w8a8_per_tensor_{model_name}_v1"
    dataset = work / "datasets" / f"sh17_pictor_construction_v2_{size}"
    dataset_yaml = dataset / "dataset.yaml"
    if not dataset_yaml.is_file():
        dest = work / "datasets"
        dest.mkdir(parents=True, exist_ok=True)
        with tarfile.open(archive, "r:gz") as stream:
            root = dest.resolve()
            for member in stream.getmembers():
                target = (dest / member.name).resolve()
                assert target == root or root in target.parents, member.name
            stream.extractall(dest, filter="data")
    assert dataset_yaml.is_file(), dataset_yaml
    data = yaml.safe_load(dataset_yaml.read_text(encoding="utf-8"))
    assert {int(k): v for k, v in data["names"].items()} == CLASSES
    data["path"] = str(dataset)
    local_yaml = work / "dataset.yaml"
    local_yaml.write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")
    validation = Path(data["val"])
    if not validation.is_absolute():
        validation = dataset / validation
    assert validation.is_dir(), validation
    count = sum(p.suffix.lower() in (".jpg", ".jpeg", ".png", ".webp") for p in validation.rglob("*"))
    assert count >= 320, count

    export_dir = work / "export"
    export_dir.mkdir(parents=True, exist_ok=True)
    local_checkpoint = export_dir / "best.pt"
    shutil.copy2(checkpoint, local_checkpoint)
    assert sha256(local_checkpoint) == sha256(checkpoint)
    args = dict(format="litert", imgsz=size, batch=1, device="cpu", nms=False,
                end2end=False, quantize=8, data=str(local_yaml), split="val", fraction=320 / count)
    print(model_name, "export start", args, flush=True)
    with recipe_override():
        exported = Path(YOLO(str(local_checkpoint)).export(**args))
    assert recipe.static_wi8_ai8()[0]["op_config"]["weight_tensor_config"]["granularity"] == qtyping.QuantGranularity.CHANNELWISE
    assert exported.is_file() and exported.stat().st_size > 1_000_000
    temporary = candidate.with_suffix(".tflite.incomplete")
    shutil.copy2(exported, temporary)
    graph = audit(temporary, size)
    digest = sha256(temporary)
    temporary.replace(candidate)
    save_json(manifest, dict(schema_version=1, model=model_name, recipe="static_wi8_ai8_weight_tensorwise",
        source_checkpoint_sha256=sha256(checkpoint), dataset_archive_sha256=sha256(archive),
        fp32_reference_sha256=sha256(fp32), calibration_split="val", calibration_images=320,
        calibration_fraction=320 / count, evaluation_split="test_not_run", export_args=args,
        artifact=str(candidate), artifact_sha256=digest, size_bytes=candidate.stat().st_size,
        graph_audit=graph, environment=VERSIONS, created_utc=datetime.now(timezone.utc).isoformat(),
        deployment_status="CANDIDATE_NOT_PROMOTED"))
    print(model_name, "export complete", digest, graph, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("model", choices=MODELS)
    run(parser.parse_args().model)
