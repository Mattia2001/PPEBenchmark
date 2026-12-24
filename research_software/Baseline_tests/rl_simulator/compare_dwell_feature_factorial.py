"""Compare the four frozen dwell/observation cells on the same validation split.

Reads saved results.csv only. Three latency seeds are averaged *within* each
training-seed/video pair; they are not treated as independent video samples.
"""

from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


CONDITIONS = ("22f / 0 ms", "23f / 0 ms", "22f / 2000 ms", "23f / 2000 ms")
VIDEOS = ("afternoon_A_allPPE_outbound", "afternoon_A_allPPE_return")
SEEDS = (10, 20, 30, 40, 50)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("run_roots", type=Path, nargs=4,
                        help="22f/0ms 23f/0ms 22f/2000ms 23f/2000ms")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    grouped = defaultdict(list)
    for condition, root in zip(CONDITIONS, args.run_roots):
        with (root / "results.csv").open(newline="", encoding="utf-8") as handle:
            for row in csv.DictReader(handle):
                if row["video"] in VIDEOS and int(row["train_seed"]) in SEEDS:
                    grouped[(condition, int(row["train_seed"]), row["video"],
                             row["controller"])].append(row)
    reward_gain = np.zeros((2, len(CONDITIONS), len(SEEDS)))
    switches = np.zeros_like(reward_gain)
    for video_index, video in enumerate(VIDEOS):
        for condition_index, condition in enumerate(CONDITIONS):
            for seed_index, seed in enumerate(SEEDS):
                agent = grouped[(condition, seed, video, "recurrent_ppo")]
                local = grouped[(condition, seed, video, "always_local")]
                if len(agent) != 3 or len(local) != 3:
                    raise ValueError(f"Missing latency seeds: {condition}, {seed}, {video}")
                reward_gain[video_index, condition_index, seed_index] = (
                    np.mean([float(row["reward"]) for row in agent]) -
                    np.mean([float(row["reward"]) for row in local]))
                switches[video_index, condition_index, seed_index] = np.mean(
                    [int(row["route_changes"]) for row in agent])

    fig, axes = plt.subplots(2, 2, figsize=(12, 8), constrained_layout=True)
    for video_index, video in enumerate(VIDEOS):
        for metric_index, (data, title, cmap, low, high, fmt) in enumerate((
            (switches[video_index], "Effective route switches", "Reds", 0, 27, ".1f"),
            (reward_gain[video_index], "Reward minus always-local", "RdYlGn", -2, 2, "+.2f"),
        )):
            ax = axes[metric_index, video_index]
            image = ax.imshow(data, cmap=cmap, vmin=low, vmax=high, aspect="auto")
            for row in range(len(CONDITIONS)):
                for col in range(len(SEEDS)):
                    ax.text(col, row, format(data[row, col], fmt),
                            ha="center", va="center", fontsize=8)
            ax.set(xticks=range(len(SEEDS)), xticklabels=SEEDS,
                   yticks=range(len(CONDITIONS)), yticklabels=CONDITIONS,
                   xlabel="Training seed", title=f"{video}\n{title}")
            fig.colorbar(image, ax=ax, shrink=.75)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, dpi=170)
    plt.close(fig)
    for index, condition in enumerate(CONDITIONS):
        for video_index, video in enumerate(VIDEOS):
            print(condition, video,
                  "mean_switches", round(float(switches[video_index, index].mean()), 2),
                  "mean_reward_gain_vs_local", round(float(reward_gain[video_index, index].mean()), 3),
                  flush=True)
    print("OUTPUT", args.output, flush=True)


if __name__ == "__main__":
    main()
