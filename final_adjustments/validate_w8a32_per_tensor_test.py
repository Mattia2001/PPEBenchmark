"""Evaluate the frozen test split for the separate W8A32 per-tensor candidate."""

import hashlib
import json
import os
import tarfile
import tempfile
from datetime import datetime, timezone
from pathlib import Path

os.environ["YOLO_AUTOINSTALL"] = "False"
import yaml
from ultralytics import YOLO


ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = ROOT / "dataset_v2/datasets/sh17_pictor_construction_v2_640_v1.tar.gz"
MODEL = ROOT / "models/android/ptq_w8a32_per_tensor_export_v1/yolo26n_640/yolo26n_640_w8a32_per_tensor.tflite"
REPORT = MODEL.with_name("heldout_test_report.json")
ARCHIVE_SHA256 = "10988e8c19b9650d2b8c8b81dcceb941911adae6f3d2cf982c37f2f8cd6656aa"
MODEL_SHA256 = "7a88ad0db595349fbe72f78f2d71aedf23f4cd5c6bebd800b67dd8c5357f16ce"


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main():
    if REPORT.exists():
        raise FileExistsError(f"Refusing to overwrite frozen report: {REPORT}")
    if sha256(ARCHIVE) != ARCHIVE_SHA256 or sha256(MODEL) != MODEL_SHA256:
        raise ValueError("Frozen input hash mismatch")
    work = Path(tempfile.gettempdir()) / "ppe_w8a32_per_tensor_quality_v1"
    dataset = work / "sh17_pictor_construction_v2_640"
    image_dir = dataset / "images/test"
    label_dir = dataset / "labels/test"
    if not image_dir.is_dir() or not label_dir.is_dir():
        work.mkdir(parents=True, exist_ok=True)
        with tarfile.open(ARCHIVE, "r:gz") as stream:
            prefix = "sh17_pictor_construction_v2_640/"
            selected = []
            for member in stream.getmembers():
                name = member.name
                if not (name == prefix + "dataset.yaml" or
                        name.startswith(prefix + "images/test/") or
                        name.startswith(prefix + "labels/test/")):
                    continue
                target = (work / name).resolve()
                if work.resolve() not in target.parents:
                    raise ValueError(f"Unsafe archive member: {name}")
                selected.append(member)
            stream.extractall(work, members=selected, filter="data")
    images = sum(p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"} for p in image_dir.iterdir())
    if images != 1107:
        raise ValueError(f"Expected 1107 frozen test images, found {images}")
    original_yaml = yaml.safe_load((dataset / "dataset.yaml").read_text(encoding="utf-8"))
    names = {int(k): v for k, v in original_yaml["names"].items()}
    if names != {0: "person", 1: "helmet", 2: "safety_vest", 3: "gloves", 4: "safety_boots"}:
        raise ValueError(f"Unexpected classes: {names}")
    local_yaml = work / "frozen_test.yaml"
    local_yaml.write_text(yaml.safe_dump({"path": str(dataset), "train": "images/test",
                                          "val": "images/test", "test": "images/test", "names": names},
                                         sort_keys=False), encoding="utf-8")
    report = {"purpose": "held_out_quality_screen_not_baseline", "model_sha256": MODEL_SHA256,
              "dataset_archive_sha256": ARCHIVE_SHA256, "test_images": images,
              "created_utc": datetime.now(timezone.utc).isoformat()}
    try:
        result = YOLO(str(MODEL), task="detect").val(data=str(local_yaml), split="test", imgsz=640,
                                                      batch=1, device="cpu", plots=False, verbose=False,
                                                      project=str(work), name="validation", exist_ok=True)
        report.update(status="PASS", precision=float(result.box.mp), recall=float(result.box.mr),
                      map50=float(result.box.map50), map50_95=float(result.box.map),
                      per_class_map50_95={name: float(result.box.maps[index]) for index, name in names.items()})
    except Exception as failure:
        report.update(status="FAILED", error=f"{type(failure).__name__}: {failure}")
    REPORT.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
