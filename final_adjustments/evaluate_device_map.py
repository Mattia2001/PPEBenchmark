"""Score Motorola prediction JSONL with the frozen Ultralytics 8.4.112 AP routine.

Predictions are obtained on the device, not from the host LiteRT CPU runtime.
Preprocessing/NMS are Android-specific, so compare with on-device FP32 controls.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import ultralytics
from ultralytics.utils.metrics import ap_per_class

ROOT = Path(__file__).resolve().parents[1]
STAGED = ROOT / "final_adjustments/device_map_v1/frozen_v2"
EXPECTED = {
    "yolo26n_640": {
        "size": 640,
        "fp32": "a6dbc77ae77382c9cf2d96c4269a063fd5e4537f5f97f2d2d9db85867fa2a571",
        "w8a32": "7a88ad0db595349fbe72f78f2d71aedf23f4cd5c6bebd800b67dd8c5357f16ce",
    },
    "yolo11n_640": {
        "size": 640,
        "fp32": "4fb1b9657531f061e2b979ba5bada6d419f274b036e4036310ab6af3d63abc1c",
        "w8a32": "686d78243825a95e58b8ccb1279f1eedfef3e0bfc854e73f8baf5a78c0875041",
    },
    "yolo26n_960": {
        "size": 960,
        "fp32": "e3effdc76809899435f8add56d3da992f539e6d50520c1ab86abd89a3dffabdb",
        "w8a32": "43ae5f2f4a3b503bf375691bfd0aaa2843e97af002b9cd23802bceab7cf5cabd",
    },
}
CLASS_NAMES = ["person", "helmet", "safety_vest", "gloves", "safety_boots"]
IOU_THRESHOLDS = np.linspace(0.5, 0.95, 10)


def iou_matrix(truth, predictions):
    if not len(truth) or not len(predictions):
        return np.zeros((len(truth), len(predictions)), dtype=np.float32)
    left = np.maximum(truth[:, None, :2], predictions[None, :, :2])
    right = np.minimum(truth[:, None, 2:], predictions[None, :, 2:])
    overlap = np.maximum(right - left, 0).prod(axis=2)
    a = np.maximum(truth[:, 2:] - truth[:, :2], 0).prod(axis=1)
    b = np.maximum(predictions[:, 2:] - predictions[:, :2], 0).prod(axis=1)
    return overlap / np.maximum(a[:, None] + b[None, :] - overlap, 1e-12)


def match(pred_classes, truth_classes, iou):
    """The default (non-SciPy) Ultralytics BaseValidator.match_predictions logic."""
    correct = np.zeros((len(pred_classes), 10), dtype=bool)
    iou = iou * (truth_classes[:, None] == pred_classes[None, :])
    for index, threshold in enumerate(IOU_THRESHOLDS):
        pairs = np.array(np.nonzero(iou >= threshold)).T
        if len(pairs):
            if len(pairs) > 1:
                pairs = pairs[np.argsort(iou[pairs[:, 0], pairs[:, 1]])[::-1]]
                pairs = pairs[np.unique(pairs[:, 1], return_index=True)[1]]
                pairs = pairs[np.unique(pairs[:, 0], return_index=True)[1]]
            correct[pairs[:, 1].astype(int), index] = True
    return correct


def read_truth(label_path):
    classes, boxes = [], []
    for line in label_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        cls, x, y, w, h = map(float, line.split())
        classes.append(int(cls))
        boxes.append((x - w / 2, y - h / 2, x + w / 2, y + h / 2))
    return np.array(classes, dtype=np.int32), np.array(boxes, dtype=np.float32).reshape(-1, 4)


def evaluate(path):
    with path.open(encoding="utf-8") as stream:
        manifest = json.loads(next(stream))
        if manifest.get("recordType") != "manifest":
            raise ValueError("First line must be a manifest")
        model, variant, accelerator = (manifest[field] for field in ("model", "variant", "accelerator"))
        if manifest["artifactSha256"] != EXPECTED[model][variant]:
            raise ValueError("Artifact SHA-256 mismatch")
        if manifest["confidenceThreshold"] != 0.001 or manifest["nmsIou"] != 0.7:
            raise ValueError("Unexpected NMS settings")
        size = EXPECTED[model]["size"]
        labels = STAGED / str(size) / "labels/test"
        images = STAGED / str(size) / "images/test"
        records = [json.loads(line) for line in stream if line.strip()]
    expected_names = {p.name for p in images.iterdir() if p.is_file()}
    names = [r["image"] for r in records]
    if len(records) != 1107 or len(set(names)) != 1107 or set(names) != expected_names:
        raise ValueError(f"Incomplete or duplicate predictions: {len(records)}")
    tp_parts, confidences, predicted_classes, target_classes = [], [], [], []
    for record in records:
        if record["recordType"] != "prediction":
            raise ValueError("Unexpected record type")
        truth_cls, truth_boxes = read_truth(labels / (Path(record["image"]).stem + ".txt"))
        target_classes.extend(truth_cls)
        boxes = record["detections"]
        if boxes:
            pred_cls = np.array([b["class"] for b in boxes], dtype=np.int32)
            conf = np.array([b["confidence"] for b in boxes], dtype=np.float32)
            pred_boxes = np.array([b["xyxy"] for b in boxes], dtype=np.float32)
            tp_parts.append(match(pred_cls, truth_cls, iou_matrix(truth_boxes, pred_boxes)))
            predicted_classes.extend(pred_cls)
            confidences.extend(conf)
    tp = np.concatenate(tp_parts) if tp_parts else np.zeros((0, 10), dtype=bool)
    p, r, ap, classes = None, None, None, None
    result = ap_per_class(tp, np.array(confidences), np.array(predicted_classes),
                          np.array(target_classes), plot=False)
    _, _, p, r, _, ap, classes, *_ = result
    per_class = {CLASS_NAMES[int(cls)]: {"ap50": float(ap[i, 0]),
                                          "map50_95": float(ap[i].mean())}
                 for i, cls in enumerate(classes)}
    report = {
        "schema_version": 1,
        "purpose": "on_device_full_frozen_test_map_estimate",
        "model": model, "variant": variant, "accelerator": accelerator,
        "artifact_sha256": manifest["artifactSha256"], "runtime": "Motorola LiteRT 2.2.0 CompiledModel",
        "ultralytics_ap_version": ultralytics.__version__, "images": len(records),
        "annotations": len(target_classes), "detections": len(predicted_classes),
        "confidence_threshold": 0.001, "nms_iou": 0.7, "max_detections": 300,
        "precision": float(np.mean(p)), "recall": float(np.mean(r)),
        "map50": float(ap[:, 0].mean()), "map50_95": float(ap.mean()),
        "per_class": per_class,
        "qualification": "Android RGB square letterbox and Android NMS; compare to same-backend FP32 control, not directly to Ultralytics host val",
    }
    report_path = path.with_suffix(".metrics.json")
    report_path.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("prediction_jsonl", type=Path)
    evaluate(parser.parse_args().prediction_jsonl)
