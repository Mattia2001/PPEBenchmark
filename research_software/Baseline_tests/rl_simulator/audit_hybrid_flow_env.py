"""Audit the optional incremental-LK 30 FPS replay; never train or open test.

Run train first, inspect it, then run validation with the same parameters.
Rows are scored only at annotated ticks; images between them feed LK only.
"""

from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

from evaluate_sparse_flow_hybrid30 import image_paths, score
from hybrid_flow_env import HybridFlowReplayCore
from quality_env import LOCAL, REMOTE
from train_hybrid_30fps import (EVAL_SEEDS, HERE, TRAIN_NAMES, TRAIN_ROOT,
                                 VALIDATION_ROOTS, VAL_NAMES, episodes,
                                 load_data)


RUN = HERE / "runs" / "hybrid30_seed10_20261119_085701"
PRICE = .07


def replay(episode, profiles, images, split, seed, mode, step_ms, setup_ms):
    core = HybridFlowReplayCore(episode.pts_ms, episode.available,
                                episode.decision_indices, *profiles,
                                lambda key: images[key], PRICE, seed,
                                flow_step_ms=step_ms, flow_setup_ms=setup_ms)
    core.reset(seed)
    rows = []
    while True:
        _, reward, done, info = core.step(mode)
        target = episode.available[core.decisions[core.position]]
        detections = core._visible_detections()
        measured = score(target.truth, detections)
        assert abs(measured["macro_f1"]-info["visible_macro_f1"]) < 1e-12
        rows.append({"split": split,
                     "episode": episode.video_id, "seed": seed,
                     "mode": "local" if mode == LOCAL else
                             ("remote_flow_zero_cost" if step_ms == 0 else "remote_flow_device_cost"),
                     "evaluation_key": target.key,
                     "source_key": info["visible_source_key"],
                     "source_age_ms": info["visible_source_age_ms"],
                     "macro_f1": measured["macro_f1"],
                     "net_reward": reward,
                     "gloves_tp": measured["gloves_tp"],
                     "gloves_fn": measured["gloves_fn"],
                     "gloves_fp": measured["gloves_fp"],
                     "glove_best_iou_sum": measured["glove_best_iou_sum"],
                     "glove_gt": measured["glove_gt"],
                     "all_fp": measured["all_fp"],
                     "expired_responses": core.flow_diagnostics["expired"],
                     "static_boxes_cumulative": core.flow_diagnostics["static_boxes"]})
        if done:
            break
    diag = core.flow_diagnostics
    return rows, {"remote_arrivals": diag["remote_arrivals"],
                  "expired": diag["expired"],
                  "charged_delay_ms_median": float(np.median(diag["charged_delay_ms"]))
                  if diag["charged_delay_ms"] else 0.0,
                  "catchup_wall_ms_median": float(np.median(diag["catchup_wall_ms"]))
                  if diag["catchup_wall_ms"] else 0.0,
                  "tick_wall_ms_median": float(np.median(diag["tick_wall_ms"]))
                  if diag["tick_wall_ms"] else 0.0}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=("train", "validation"), required=True)
    parser.add_argument("--max-episodes", type=int, default=None)
    parser.add_argument("--flow-step-ms", type=float, default=4.02)
    parser.add_argument("--flow-setup-ms", type=float, default=.85)
    args = parser.parse_args()
    if args.flow_step_ms < 0 or args.flow_setup_ms < 0:
        parser.error("Tracker costs must be nonnegative")
    roots = (TRAIN_ROOT,) if args.split == "train" else VALIDATION_ROOTS
    names = TRAIN_NAMES if args.split == "train" else VAL_NAMES
    pool = episodes(roots, names, "train" if args.split == "train" else "val")
    if args.max_episodes is not None:
        pool = pool[:args.max_episodes]
    paths = image_paths(roots)
    _, _, local_profile, remote_profile = load_data()
    profiles = local_profile, remote_profile
    records, diagnostics = [], []
    for episode in pool:
        images = {}
        for frame in episode.available.values():
            path = paths[frame.key]
            image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
            if image is None:
                raise ValueError(f"Unreadable camera frame: {path}")
            images[frame.key] = cv2.resize(image, None, fx=.5, fy=.5,
                                           interpolation=cv2.INTER_AREA)
        for seed in EVAL_SEEDS:
            for mode, step_ms, setup_ms in ((LOCAL, 0, 0),
                                             (REMOTE, 0, 0),
                                             (REMOTE, args.flow_step_ms,
                                              args.flow_setup_ms)):
                rows, diag = replay(episode, profiles, images, args.split, seed, mode,
                                    step_ms, setup_ms)
                records.extend(rows)
                diagnostics.append({"episode": episode.video_id, "seed": seed,
                                    "mode": rows[0]["mode"], **diag})
        print("PROCESSED", episode.video_id, len(images), "camera frames", flush=True)
    tag = args.split + ("_smoke" if args.max_episodes is not None else "")
    if (args.flow_step_ms, args.flow_setup_ms) != (4.02, .85):
        tag += f"_step{args.flow_step_ms:g}_setup{args.flow_setup_ms:g}"
    path = RUN / f"incremental_flow_env_{tag}_ticks.csv"
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=records[0].keys())
        writer.writeheader()
        writer.writerows(records)
    grouped = defaultdict(list)
    for row in records:
        grouped[(row["episode"], row["mode"])].append(row)
    summary = []
    for (episode, mode), rows in grouped.items():
        gt = sum(r["glove_gt"] for r in rows)
        values = {"episode": episode, "mode": mode, "ticks": len(rows),
                  "macro_f1_mean": float(np.mean([r["macro_f1"] for r in rows])),
                  "net_reward_mean": float(np.mean([r["net_reward"] for r in rows])),
                  "glove_recall": sum(r["gloves_tp"] for r in rows)/gt if gt else None,
                  "glove_best_iou_mean": sum(r["glove_best_iou_sum"] for r in rows)/gt if gt else None,
                  "all_fp_per_tick": sum(r["all_fp"] for r in rows)/len(rows),
                  "source_age_ms_median": float(np.median([
                      r["source_age_ms"] for r in rows if r["source_age_ms"] is not None])),
                  "expired_responses": max(r["expired_responses"] for r in rows)}
        summary.append(values)
        print(episode, mode, "F1", round(values["macro_f1_mean"], 3),
              "net", round(values["net_reward_mean"], 3),
              "glove recall", round(values["glove_recall"], 3), flush=True)
    for stem, rows in (("summary", summary), ("diagnostics", diagnostics)):
        output = RUN / f"incremental_flow_env_{tag}_{stem}.csv"
        with output.open("w", encoding="utf-8", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)
    print("OUTPUT", path, flush=True)


if __name__ == "__main__":
    main()
