"""Validate a replay JSONL and report deployment-threshold detection counts.

This is a pilot IoU=0.5, one-to-one matching screen, not COCO mAP. Boots are
excluded because this corpus has no boots annotations. The test split should
remain sealed until model and policy choices are frozen.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path


CLASSES = ("person", "helmet", "safety_vest", "gloves")


def iou(a, b):
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    intersection = max(0, x2 - x1) * max(0, y2 - y1)
    area_a = (a[2] - a[0]) * (a[3] - a[1])
    area_b = (b[2] - b[0]) * (b[3] - b[1])
    return intersection / (area_a + area_b - intersection) if area_a + area_b > intersection else 0


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--replay-root", type=Path, required=True)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--video-id", help="score one video after validating the complete replay")
    parser.add_argument("--time-third", type=int, choices=(1, 2, 3),
                        help="score one consecutive third of --video-id")
    args = parser.parse_args()
    if args.time_third and not args.video_id:
        parser.error("--time-third requires --video-id")
    root = args.replay_root
    with (root / "frames.csv").open(newline="", encoding="utf-8") as handle:
        frames = list(csv.DictReader(handle))
    with (root / "ground_truth_boxes.csv").open(newline="", encoding="utf-8") as handle:
        boxes = list(csv.DictReader(handle))
    with args.predictions.open(encoding="utf-8") as handle:
        records = [json.loads(line) for line in handle]
    manifest, predictions = records[0], records[1:]
    assert manifest["recordType"] == "manifest"
    assert len(predictions) == len(frames) == manifest["frameCount"]
    assert [p["frameKey"] for p in predictions] == [f["frame_key"] for f in frames]
    if args.video_id:
        selected = [(f, p) for f, p in zip(frames, predictions)
                    if f["video_id"] == args.video_id]
        if not selected:
            raise ValueError(f"Unknown video ID: {args.video_id}")
        frames = [f for f, _ in selected]
        predictions = [p for _, p in selected]
        boxes = [b for b in boxes if b["video_id"] == args.video_id]
        if args.time_third:
            start = len(frames) * (args.time_third - 1) // 3
            end = len(frames) * args.time_third // 3
            frames = frames[start:end]
            predictions = predictions[start:end]
            selected_keys = {f["frame_key"] for f in frames}
            boxes = [b for b in boxes if b["frame_key"] in selected_keys]
    gt = defaultdict(lambda: defaultdict(list))
    for box in boxes:
        gt[box["frame_key"]][box["label"]].append(
            [float(box[k]) for k in ("xtl", "ytl", "xbr", "ybr")]
        )
    counts = {name: dict(tp=0, fp=0, fn=0, iou_sum=0.0) for name in CLASSES}
    for frame, prediction in zip(frames, predictions):
        width, height = int(frame["width"]), int(frame["height"])
        assert prediction["frameWidth"] == width and prediction["frameHeight"] == height
        for detection in prediction["detections"]:
            coords = detection["xyxy"]
            assert len(coords) == 4 and all(math.isfinite(value) for value in coords)
            assert 0 <= coords[0] < coords[2] <= width
            assert 0 <= coords[1] < coords[3] <= height
            assert 0 <= detection["confidence"] <= 1
        key = frame["frame_key"]
        for name in CLASSES:
            truths = gt[key][name]
            candidates = sorted((d for d in prediction["detections"] if d["className"] == name),
                                key=lambda d: d["confidence"], reverse=True)
            matched = set()
            for detection in candidates:
                ranked = sorted(((iou(detection["xyxy"], truth), j)
                                 for j, truth in enumerate(truths) if j not in matched), reverse=True)
                if ranked and ranked[0][0] >= 0.5:
                    overlap, j = ranked[0]
                    matched.add(j)
                    counts[name]["tp"] += 1
                    counts[name]["iou_sum"] += overlap
                else:
                    counts[name]["fp"] += 1
            counts[name]["fn"] += len(truths) - len(matched)
    print(f"Model: {manifest['model']} | backend: {manifest.get('backend', 'remote')} | frames: {len(frames)} | video: {args.video_id or 'all'} | third: {args.time_third or 'all'}")
    print("class           TP   FP   FN  precision recall mean_matched_IoU")
    for name, item in counts.items():
        tp, fp, fn = item["tp"], item["fp"], item["fn"]
        precision = tp / (tp + fp) if tp + fp else 0
        recall = tp / (tp + fn) if tp + fn else 0
        mean_iou = item["iou_sum"] / tp if tp else 0
        print(f"{name:14} {tp:3}  {fp:3}  {fn:3}  {precision:8.3f} {recall:6.3f} {mean_iou:16.3f}")


if __name__ == "__main__":
    main()
