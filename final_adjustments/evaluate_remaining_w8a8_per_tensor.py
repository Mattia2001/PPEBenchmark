"""Held-out FP32/PTQ comparison for the two remaining local models."""

import argparse
import hashlib
import json
import tempfile
from pathlib import Path

from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]
CONFIG = {
    "yolo11n_640": (640,
        "final_adjustments/YOLO11n dataset v2/yolo11n_sh17_pictor_construction_v2_640_best_fp32/yolo11n_sh17_pictor_construction_v2_640_best_fp32.tflite"),
    "yolo26n_960": (960,
        "final_adjustments/input_960_no_oversampling/yolo26n_sh17_pictor_construction_v2_960_best_fp32/yolo26n_sh17_pictor_construction_v2_960_best_fp32.tflite"),
}


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def measure(name, path, dataset_yaml, size):
    metrics = YOLO(str(path), task="detect").val(
        data=str(dataset_yaml), split="test", imgsz=size, batch=1, device="cpu", workers=0,
        plots=False, verbose=False, project=str(dataset_yaml.parent / "validation_runs"),
        name=name, exist_ok=True)
    return dict(variant=name, artifact=str(path), sha256=sha256(path),
                precision=float(metrics.box.mp), recall=float(metrics.box.mr),
                map50=float(metrics.box.map50), map50_95=float(metrics.box.map),
                per_class_map50_95={label: float(value) for label, value in
                    zip(("person", "helmet", "safety_vest", "gloves", "safety_boots"), metrics.box.maps)})


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("model", choices=CONFIG)
    args = parser.parse_args()
    size, fp32_name = CONFIG[args.model]
    dataset = Path(tempfile.gettempdir()) / f"ppe_w8a8_per_tensor_{args.model}_v1"
    dataset_yaml = dataset / "dataset.yaml"
    fp32 = ROOT / fp32_name
    out = ROOT / "models/android/ptq_per_tensor_v1" / args.model
    ptq = out / f"{args.model}_w8a8_per_tensor.tflite"
    manifest = json.loads((out / "export_manifest.json").read_text(encoding="utf-8"))
    assert dataset_yaml.is_file() and fp32.is_file() and ptq.is_file()
    assert sha256(fp32) == manifest["fp32_reference_sha256"]
    assert sha256(ptq) == manifest["artifact_sha256"]
    destination = out / "held_out_test_accuracy.json"
    assert not destination.exists(), "Existing frozen-test result; do not overwrite"
    results = [measure("fp32_reference", fp32, dataset_yaml, size),
               measure("w8a8_per_tensor", ptq, dataset_yaml, size)]
    temporary = destination.with_suffix(".json.incomplete")
    temporary.write_text(json.dumps(dict(schema_version=1, model=args.model,
        split="frozen_test", results=results), indent=2), encoding="utf-8")
    temporary.replace(destination)
    print(json.dumps(results, indent=2), flush=True)
