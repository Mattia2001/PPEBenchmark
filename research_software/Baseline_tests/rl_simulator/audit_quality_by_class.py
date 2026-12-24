"""Per-class detection audit on the seven train videos; never loads test/val.

Reports one-to-one matching at IoU 0.5, matching the pilot quality metric.
The IoU-threshold sensitivity is diagnostic, not a replacement reward.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path

from quality_env import CLASSES, load_frames, overlap


def match(truth, detections, class_name, threshold=0.5):
    gt = [item["box"] for item in truth if item["label"] == class_name]
    predicted = sorted((item for item in detections if item["className"] == class_name),
                       key=lambda item: item["confidence"], reverse=True)
    used, matched_ious = set(), []
    for item in predicted:
        options = [(overlap(item["xyxy"], box), index)
                   for index, box in enumerate(gt) if index not in used]
        best_iou, best_index = max(options, default=(0.0, -1))
        if best_iou >= threshold:
            used.add(best_index)
            matched_ious.append(best_iou)
    tp = len(used)
    return tp, len(predicted) - tp, len(gt) - tp, matched_ious


def specifications(base):
    b = base / "quality_frames_v1"
    a = base / "quality_frames_A_v1"
    e = base / "quality_frames_expanded_v1"
    local = "runs/local_yolo26n640_fp32_npu/predictions.jsonl"
    remote = "runs/remote_yolo26n960_720p_jpeg80/predictions.jsonl"
    return [
        (b, "morning_B_allPPE_outbound", "local_npu_1794304856129.jsonl", "remote_yolo26n960.jsonl"),
        (a, "morning_A_noVest", "local_npu_1794389633254.jsonl", "remote_yolo26n960_A_v1.jsonl"),
        *[(e, name, local, remote) for name in (
            "morning_B_allPPE_return", "morning_A_noGloves", "morning_B_noHelmet",
            "morning_B_allPPE_occlusion", "afternoon_A_allPPE_artificial")],
    ]


def audit(threshold):
    base = Path(__file__).resolve().parent.parent / "Video_ground_truth"
    summary = defaultdict(lambda: [0, 0, 0, []])
    by_video = defaultdict(lambda: [0, 0, 0, []])
    for root, video, local_file, remote_file in specifications(base):
        frames = load_frames(root, video, local_file, remote_file)
        for frame in frames:
            for route, detections in (("LOCAL", frame.local), ("REMOTE", frame.remote)):
                for name in CLASSES:
                    tp, fp, fn, ious = match(frame.truth, detections, name, threshold)
                    for bucket in (summary[(route, name)], by_video[(video, route, name)]):
                        bucket[0] += tp
                        bucket[1] += fp
                        bucket[2] += fn
                        bucket[3].extend(ious)
    return summary, by_video


def row(label, data):
    tp, fp, fn, ious = data
    precision = tp / (tp + fp) if tp + fp else float("nan")
    recall = tp / (tp + fn) if tp + fn else float("nan")
    mean_iou = sum(ious) / len(ious) if ious else float("nan")
    def show(value):
        return "n/a" if value != value else f"{value:.3f}"
    print(f"{label:48} {tp:4} {fp:4} {fn:4} {show(precision):>7} {show(recall):>7} {show(mean_iou):>7}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--threshold", type=float, default=0.5)
    args = parser.parse_args()
    if not 0 < args.threshold <= 1:
        parser.error("threshold must be in (0, 1]")
    summary, by_video = audit(args.threshold)
    print(f"Train only; matching IoU >= {args.threshold}; TP FP FN precision recall mean_matched_IoU")
    print("SUMMARY (514 annotated frames, seven complete videos)")
    for name in CLASSES:
        for route in ("LOCAL", "REMOTE"):
            row(f"{route} {name}", summary[(route, name)])
    print("\nBY VIDEO")
    for _, video, _, _ in specifications(Path(__file__).resolve().parent.parent / "Video_ground_truth"):
        print(video)
        for name in CLASSES:
            for route in ("LOCAL", "REMOTE"):
                row(f"  {route} {name}", by_video[(video, route, name)])


if __name__ == "__main__":
    main()
