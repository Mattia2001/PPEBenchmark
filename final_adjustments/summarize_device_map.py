"""Summarize completed Motorola full-test AP reports against same-backend FP32 controls."""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "final_adjustments/device_map_v1"
PRED = BASE / "predictions"
MODELS = ("yolo26n_640", "yolo11n_640", "yolo26n_960")
BACKENDS = ("NPU", "GPU")


def main():
    lines = [
        "# W8A32 per-tensor: full frozen-test AP estimate on Motorola",
        "",
        "This is an **on-device estimate**, computed from 1107 frozen-test images and 3446 annotations "
        "per run. Inference ran through LiteRT 2.2.0 CompiledModel on the Motorola Edge 60 Pro. "
        "The Android RGB/square-letterbox pipeline generated predictions using confidence 0.001, "
        "class-aware NMS IoU 0.7, and max 300 detections; Ultralytics 8.4.112 `ap_per_class` "
        "computed AP at IoU 0.50:0.95. The Android pipeline is not identical to the notebook's "
        "Ultralytics host validation, so compare each candidate with its *same-device, same-backend* "
        "FP32 control, not directly with host mAP.",
        "",
        "| Model | Backend | FP32 mAP50–95 | W8A32 mAP50–95 | Delta | FP32 mAP50 | W8A32 mAP50 |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    summary = {"schema_version": 1, "method": "same-backend full held-out AP estimate", "comparisons": []}
    for model in MODELS:
        for backend in BACKENDS:
            pair = {}
            for variant in ("fp32", "w8a32"):
                path = PRED / f"device_map_{model}_{backend}_{variant}.metrics.json"
                pair[variant] = json.loads(path.read_text(encoding="utf-8"))
                if pair[variant]["images"] != 1107 or pair[variant]["annotations"] != 3446:
                    raise ValueError(f"Incomplete evaluation: {path}")
            ref, cand = pair["fp32"], pair["w8a32"]
            delta = cand["map50_95"] - ref["map50_95"]
            summary["comparisons"].append({
                "model": model, "backend": backend,
                "reference_sha256": ref["artifact_sha256"],
                "candidate_sha256": cand["artifact_sha256"],
                "fp32_map50_95": ref["map50_95"],
                "w8a32_map50_95": cand["map50_95"],
                "delta_map50_95": delta,
                "fp32_map50": ref["map50"],
                "w8a32_map50": cand["map50"],
                "per_class_delta_map50_95": {
                    name: cand["per_class"][name]["map50_95"] - ref["per_class"][name]["map50_95"]
                    for name in cand["per_class"]
                },
            })
            lines.append(f"| {model} | {backend} | {ref['map50_95']:.4f} | "
                         f"{cand['map50_95']:.4f} | {delta:+.4f} | "
                         f"{ref['map50']:.4f} | {cand['map50']:.4f} |")
    lines += ["", "The per-class results, precise values, artifact hashes and raw predictions "
              "are preserved in `predictions/`. This is not an acquisition baseline (no camera, "
              "network or E2E latency). Placement evidence is documented separately.", ""]
    (BASE / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (BASE / "README.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
