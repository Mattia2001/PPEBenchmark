"""Offline three-way visible-box audit: LOCAL, raw REMOTE, REMOTE+LK.

The exact same always-local/always-remote latency seeds and annotated ticks are
used. LK receives source-to-current camera frames only. Parameters are frozen
before validation; use --split train first, then --split validation.
"""

from __future__ import annotations

import argparse
import csv
import json
import time
from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np

from audit_hybrid30_quality import class_counts
from quality_env import quality
from sparse_box_flow import propagate
from train_hybrid_30fps import (EVAL_SEEDS, HERE, TRAIN_NAMES, TRAIN_ROOT,
                                 VALIDATION_ROOTS, VAL_NAMES, episodes,
                                 evaluate, load_data)


RUN = HERE / "runs" / "hybrid30_seed10_20261119_085701"
SCALE = .5
PRICE = .07


def image_paths(roots):
    paths = {}
    for root in roots:
        for row in csv.DictReader((root / "frames.csv").open(encoding="utf-8", newline="")):
            if row["frame_key"] in paths:
                raise ValueError("Duplicate image key")
            paths[row["frame_key"]] = root / row["image_path"]
    return paths


def score(truth, detections):
    row = {"macro_f1": quality(truth, detections)}
    tp, fp, fn = class_counts(truth, detections, "gloves")
    row.update({"gloves_tp": tp, "gloves_fp": fp, "gloves_fn": fn})
    row["all_fp"] = sum(class_counts(truth, detections, name)[1]
                        for name in ("person", "helmet", "safety_vest", "gloves"))
    # Mean best IoU per GT glove, counting a true missing detection as zero.
    from quality_env import overlap
    gt = [x["box"] for x in truth if x["label"] == "gloves"]
    pred = [x["xyxy"] for x in detections if x["className"] == "gloves"]
    row["glove_best_iou_sum"] = sum(max((overlap(a, b) for b in pred), default=0.0)
                                    for a in gt)
    row["glove_gt"] = len(gt)
    return row


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=("train", "validation"), required=True)
    args = parser.parse_args()
    roots = (TRAIN_ROOT,) if args.split == "train" else VALIDATION_ROOTS
    names = TRAIN_NAMES if args.split == "train" else VAL_NAMES
    pool = episodes(roots, names, "train" if args.split == "train" else "val")
    paths = image_paths(roots)
    _, _, lp, rp = load_data()

    @lru_cache(maxsize=96)
    def gray(key):
        image = cv2.imread(str(paths[key]), cv2.IMREAD_GRAYSCALE)
        if image is None:
            raise ValueError(f"Unreadable camera frame: {paths[key]}")
        return cv2.resize(image, None, fx=SCALE, fy=SCALE,
                          interpolation=cv2.INTER_AREA)

    records = []
    for ep in pool:
        by_key = {frame.key: frame for frame in ep.available.values()}
        key_to_index = {frame.key: i for i, frame in ep.available.items()}
        cache = {}
        for seed in EVAL_SEEDS:
            local_rows = evaluate(ep, (lp, rp), PRICE, seed, "always_local")
            remote_rows = evaluate(ep, (lp, rp), PRICE, seed, "always_remote")
            for local_row, remote_row in zip(local_rows, remote_rows):
                if local_row["evaluation_key"] != remote_row["evaluation_key"]:
                    raise AssertionError("GT ticks differ")
                target = by_key[remote_row["evaluation_key"]]
                raw_source = by_key.get(remote_row["visible_source_key"])
                local_source = by_key.get(local_row["visible_source_key"])
                local_det = local_source.local if local_source else ()
                raw_det = raw_source.remote if raw_source else ()
                results = {"local": (local_det, (), 0.0),
                           "remote_raw": (raw_det, (), 0.0)}
                if raw_source:
                    first, last = key_to_index[raw_source.key], key_to_index[target.key]
                    if first > last:
                        raise AssertionError("Future remote detection exposed")
                    pair = (first, last)
                    if pair not in cache:
                        start = time.perf_counter()
                        images = [gray(ep.available[i].key) for i in range(first, last + 1)]
                        no_fallback = propagate(raw_det, images, target.width,
                                                target.height, SCALE, False)
                        with_fallback = propagate(raw_det, images, target.width,
                                                  target.height, SCALE, True)
                        cache[pair] = (no_fallback, with_fallback,
                                       (time.perf_counter() - start) * 1000)
                    no_fallback, with_fallback, elapsed = cache[pair]
                    results["remote_flow"] = (*no_fallback, elapsed)
                    results["remote_flow_person_fallback"] = (*with_fallback, elapsed)
                else:
                    results["remote_flow"] = ((), (), 0.0)
                    results["remote_flow_person_fallback"] = ((), (), 0.0)
                for method, (detections, diagnostics, elapsed) in results.items():
                    measured = score(target.truth, detections)
                    records.append({"split": args.split, "episode": ep.video_id,
                                    "seed": seed, "evaluation_key": target.key,
                                    "method": method,
                                    "source_key": (local_row if method == "local" else remote_row)
                                                  ["visible_source_key"],
                                    "source_age_ms": (local_row if method == "local" else remote_row)
                                                     ["visible_source_age_ms"],
                                    **measured,
                                    "remote_interval_price": 0.0 if method == "local" else PRICE,
                                    "net_reward": measured["macro_f1"] -
                                                  (0.0 if method == "local" else PRICE),
                                    "tracked_boxes": sum(d.status in ("tracked", "expanded") for d in diagnostics),
                                    "fallback_boxes": sum(d.status == "person_fallback" for d in diagnostics),
                                    "static_boxes": sum(d.status not in ("tracked", "expanded", "person_fallback", "same_frame")
                                                        for d in diagnostics),
                                    "pair_processing_ms": elapsed})
        print("PROCESSED", ep.video_id, "camera frames", len(ep.available),
              "evaluation ticks", len(local_rows), flush=True)
    output = RUN / f"sparse_flow_{args.split}_ticks.csv"
    with output.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=records[0].keys())
        writer.writeheader()
        writer.writerows(records)
    grouped = defaultdict(list)
    for row in records:
        grouped[(row["episode"], row["method"])].append(row)
    summary = []
    for (episode, method), rows in grouped.items():
        tp, fn = sum(r["gloves_tp"] for r in rows), sum(r["gloves_fn"] for r in rows)
        gt = sum(r["glove_gt"] for r in rows)
        summary.append({"split": args.split, "episode": episode, "method": method,
                        "ticks": len(rows),
                        "macro_f1_mean": float(np.mean([r["macro_f1"] for r in rows])),
                        "net_reward_mean": float(np.mean([r["net_reward"] for r in rows])),
                        "glove_recall": tp / (tp + fn) if tp + fn else None,
                        "glove_best_iou_mean": sum(r["glove_best_iou_sum"] for r in rows) / gt if gt else None,
                        "glove_fp_per_tick": sum(r["gloves_fp"] for r in rows) / len(rows),
                        "all_fp_per_tick": sum(r["all_fp"] for r in rows) / len(rows),
                        "fallback_boxes": sum(r["fallback_boxes"] for r in rows),
                        "static_boxes": sum(r["static_boxes"] for r in rows),
                        "processing_ms_median": float(np.median([r["pair_processing_ms"] for r in rows]))})
    destination = RUN / f"sparse_flow_{args.split}_summary.csv"
    with destination.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=summary[0].keys())
        writer.writeheader()
        writer.writerows(summary)
    for row in summary:
        print(row["episode"], row["method"], "F1", round(row["macro_f1_mean"], 3),
              "net", round(row["net_reward_mean"], 3),
              "glove_recall", round(row["glove_recall"], 3),
              "glove_IOU", round(row["glove_best_iou_mean"], 3),
              "FP/tick", round(row["all_fp_per_tick"], 2), flush=True)
    print("OUTPUT", destination)


if __name__ == "__main__":
    main()
