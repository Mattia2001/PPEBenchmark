"""Descriptive quality/offload frontier across frozen multi-seed price runs.

Latency seeds are averaged within each training seed and video. Uncertainty
bars show variation over five training seeds, not over independent videos.
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


VIDEOS = ("afternoon_A_allPPE_outbound", "afternoon_A_allPPE_return")


def read_run(root):
    protocol = json.loads((root / "protocol.json").read_text(encoding="utf-8"))
    if int(protocol.get("min_dwell_ms", 0)) != 0 or protocol.get("observation_dwell_feature", False):
        raise ValueError(f"Expected 22f/0ms: {root}")
    with (root / "results.csv").open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    return float(protocol["price"]), rows


def seed_metrics(rows, videos=VIDEOS):
    """One record per training seed, weighted across the two video lengths."""
    by_seed = defaultdict(list)
    for row in rows:
        if row["video"] in videos and row["controller"] == "recurrent_ppo":
            by_seed[int(row["train_seed"])].append(row)
    if len(by_seed) != 5:
        raise ValueError(f"Expected five training seeds, got {sorted(by_seed)}")
    seed_values = []
    for seed, group in sorted(by_seed.items()):
        if len(group) != 3 * len(videos):
            raise ValueError(f"Unexpected validation record count for seed {seed}")
        steps = sum(int(row["steps"]) for row in group)
        seed_values.append({
            "quality": sum(float(row["raw_quality_sum"]) for row in group) / steps,
            "offload": sum(int(row["remote_requests"]) for row in group) / steps,
            "reward": sum(float(row["reward"]) for row in group) / steps,
            "switches_per_video": np.mean([int(row["route_changes"]) for row in group]),
        })
    return seed_values


def metrics(seed_values):
    return {f"{name}_{stat}": float(getattr(np, stat)([v[name] for v in seed_values]))
            for name in seed_values[0] for stat in ("mean", "std")}


def static_baseline(rows, controller):
    selected = [row for row in rows if row["video"] in VIDEOS and
                row["controller"] == controller and row["train_seed"] == "10"]
    steps = sum(int(row["steps"]) for row in selected)
    return (sum(float(row["raw_quality_sum"]) for row in selected) / steps,
            sum(int(row["remote_requests"]) for row in selected) / steps)


def area_baselines(path):
    if path is None:
        return {}
    with path.open(newline="", encoding="utf-8") as handle:
        source = list(csv.DictReader(handle))
    grouped = defaultdict(list)
    for row in source:
        if row["video"] in VIDEOS:
            grouped[float(row["price"])].append(row)
    result = {}
    for price, group in grouped.items():
        if len(group) != 6:
            raise ValueError(f"Expected six area-rule records at price {price}")
        steps = sum(int(row["steps"]) for row in group)
        result[price] = (
            sum(float(row["raw_quality_sum"]) for row in group) / steps,
            sum(int(row["remote_requests"]) for row in group) / steps,
        )
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("run_roots", nargs="+", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--area-rule-csv", type=Path)
    args = parser.parse_args()
    data = sorted((price, root, rows)
                  for root in args.run_roots for price, rows in (read_run(root),))
    prices = [entry[0] for entry in data]
    if len(set(prices)) != len(prices):
        raise ValueError(f"Duplicate prices: {prices}")
    rows = []
    individual = {}
    per_video = []
    for price, root, run_rows in data:
        individual[price] = seed_metrics(run_rows)
        rows.append({"price": price, "run_root": str(root), **metrics(individual[price])})
        for video in VIDEOS:
            per_video.append({"price": price, "video": video,
                              **metrics(seed_metrics(run_rows, (video,)))})
    static = {name: static_baseline(data[0][2], name)
              for name in ("always_local", "always_remote")}
    area = area_baselines(args.area_rule_csv)
    if area and set(area) != set(prices):
        raise ValueError(f"Area-rule prices {sorted(area)} differ from RL prices {prices}")
    for row in rows:
        row["nondominated_mean"] = not any(
            other is not row and
            other["quality_mean"] >= row["quality_mean"] and
            other["offload_mean"] <= row["offload_mean"] and
            (other["quality_mean"] > row["quality_mean"] or
             other["offload_mean"] < row["offload_mean"])
            for other in rows)
        # The empirical static policies can dominate a learned point too.
        row["nondominated_mean"] &= not any(
            q >= row["quality_mean"] and off <= row["offload_mean"] and
            (q > row["quality_mean"] or off < row["offload_mean"])
            for q, off in (*static.values(), *area.values()))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.with_suffix(".csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    with args.output.with_name(args.output.stem + "_per_video.csv").open(
            "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=per_video[0].keys())
        writer.writeheader()
        writer.writerows(per_video)
    fig, ax = plt.subplots(figsize=(8, 5), constrained_layout=True)
    label_offsets = {
        0.005: (-28, -18), 0.015: (8, -18), 0.03: (-58, -20),
        0.05: (8, -22), 0.07: (8, 10), 0.08: (8, -14),
    }
    for row in rows:
        color = "#16803c" if row["nondominated_mean"] else "#9b5b25"
        for seed_point in individual[row["price"]]:
            ax.scatter(seed_point["offload"], seed_point["quality"],
                       marker=".", s=35, color=color, alpha=.28)
        ax.errorbar(row["offload_mean"], row["quality_mean"],
                    xerr=row["offload_std"], yerr=row["quality_std"],
                    fmt="o", color=color, capsize=3)
        ax.annotate(f"p={row['price']:g}",
                    (row["offload_mean"], row["quality_mean"]),
                    xytext=label_offsets.get(row["price"], (6, 6)),
                    textcoords="offset points", fontsize=8)
    for name, (quality, offload) in static.items():
        ax.scatter(offload, quality, marker="s", s=55, color="#2563a6")
        ax.annotate(name, (offload, quality), xytext=(5, 5),
                    textcoords="offset points", fontsize=8)
    area_locations = defaultdict(list)
    for price, (quality, offload) in area.items():
        area_locations[(round(quality, 6), round(offload, 6))].append(price)
    for quality, offload in area_locations:
        ax.scatter(offload, quality, marker="^", s=55, color="#7451a8")
    ax.scatter([], [], marker="^", s=55, color="#7451a8",
               label="Area rule (train-selected)")
    ax.scatter([], [], marker="o", s=55, color="#16803c",
               label="RL mean: non-dominated")
    ax.scatter([], [], marker="o", s=55, color="#9b5b25",
               label="RL mean: dominated")
    ax.set(xlabel="Remote requests / decision", ylabel="Scored macro-F1 / decision",
           title="Validation: mean over five training seeds (two videos)")
    ax.grid(alpha=.2)
    ax.legend(loc="lower right", fontsize=8)
    fig.savefig(args.output, dpi=170)
    plt.close(fig)
    for row in rows:
        print("PRICE", row["price"], "quality", round(row["quality_mean"], 4),
              "offload", round(row["offload_mean"], 4),
              "switches/video", round(row["switches_per_video_mean"], 2),
              "nondominated_mean", row["nondominated_mean"], flush=True)
    print("STATIC", static, flush=True)
    print("AREA RULE", area, flush=True)
    print("OUTPUT", args.output, flush=True)


if __name__ == "__main__":
    main()
