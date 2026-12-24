"""Measure held-out CPU mAP of the two new default per-channel W8A32 exports."""

import argparse
import hashlib
import json
import tarfile
import tempfile
from datetime import datetime, timezone
from pathlib import Path

import yaml
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]
CONFIG = {
    "yolo11n_640": (640, "dataset_v2/datasets/sh17_pictor_construction_v2_640_v1.tar.gz",
                    "10988e8c19b9650d2b8c8b81dcceb941911adae6f3d2cf982c37f2f8cd6656aa"),
    "yolo26n_960": (960, "final_adjustments/datasets/sh17_pictor_construction_v2_960_v1.tar.gz",
                    "4591dad0f56bea8e61118b4dd4f2f9d7756e35d5aaf481e12979b137759d2b97"),
}
NAMES = {0: "person", 1: "helmet", 2: "safety_vest", 3: "gloves", 4: "safety_boots"}


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main(name):
    size, archive_name, archive_hash = CONFIG[name]
    archive_path = ROOT / archive_name
    model = ROOT / "models/android/ptq_w8a32_per_channel_v1" / name / f"{name}_w8a32_per_channel.tflite"
    manifest = json.loads(model.with_suffix(".json").read_text(encoding="utf-8"))
    report_path = model.with_name("heldout_test_report.json")
    if report_path.exists():
        raise FileExistsError(report_path)
    if sha256(archive_path) != archive_hash or sha256(model) != manifest["artifact_sha256"]:
        raise ValueError("Frozen input SHA-256 mismatch")
    work = Path(tempfile.gettempdir()) / f"ppe_w8a32_per_channel_quality_{name}_v1"
    prefix = f"sh17_pictor_construction_v2_{size}/"
    dataset = work / f"sh17_pictor_construction_v2_{size}"
    image_dir = dataset / "images/test"
    label_dir = dataset / "labels/test"
    if not image_dir.exists() or not label_dir.exists() or len(list(image_dir.iterdir())) != 1107:
        work.mkdir(parents=True, exist_ok=True)
        with tarfile.open(archive_path, "r|gz") as archive:
            for member in archive:
                if not member.isfile():
                    continue
                path = member.name
                if not (path == prefix + "dataset.yaml" or path.startswith(prefix + "images/test/")
                        or path.startswith(prefix + "labels/test/")):
                    continue
                target = (work / path).resolve()
                if work.resolve() not in target.parents:
                    raise ValueError(f"Unsafe archive member: {path}")
                target.parent.mkdir(parents=True, exist_ok=True)
                with target.open("wb") as output, archive.extractfile(member) as source:
                    while chunk := source.read(1024 * 1024):
                        output.write(chunk)
    count = sum(path.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"} for path in image_dir.iterdir())
    if count != 1107:
        raise ValueError(f"Expected 1107 test images, found {count}")
    original = yaml.safe_load((dataset / "dataset.yaml").read_text(encoding="utf-8"))
    names = {int(k): v for k, v in original["names"].items()}
    if names != NAMES:
        raise ValueError(f"Unexpected class mapping: {names}")
    config = work / "frozen_test.yaml"
    config.write_text(yaml.safe_dump({"path": str(dataset), "train": "images/test",
                                      "val": "images/test", "test": "images/test", "names": names},
                                     sort_keys=False), encoding="utf-8")
    metrics = YOLO(str(model), task="detect").val(data=str(config), split="test", imgsz=size,
        batch=1, device="cpu", workers=0, plots=False, verbose=False,
        project=str(work), name="validation", exist_ok=True)
    report = {"purpose": "held_out_cpu_quality", "model": name, "runtime": "LiteRT 2.1.5 CPU",
              "artifact_sha256": manifest["artifact_sha256"], "dataset_archive_sha256": archive_hash,
              "test_images": count, "precision": float(metrics.box.mp), "recall": float(metrics.box.mr),
              "map50": float(metrics.box.map50), "map50_95": float(metrics.box.map),
              "per_class_map50_95": {class_name: float(metrics.box.maps[i]) for i, class_name in names.items()},
              "created_utc": datetime.now(timezone.utc).isoformat()}
    report_path.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("model", choices=CONFIG)
    main(parser.parse_args().model)
