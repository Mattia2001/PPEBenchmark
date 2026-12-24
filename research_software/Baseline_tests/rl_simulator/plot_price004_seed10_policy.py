"""Plot frozen 21f/PRICE=.040/seed10 policy on already-reused validation windows.

Reads only saved evaluation CSVs. The static-route advantage is diagnostic,
not the exact counterfactual value of switching a hybrid trajectory. No fit,
validation rerun, test access, or policy selection occurs here.
"""

from __future__ import annotations

import csv
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


HERE = Path(__file__).resolve().parent
BASE = (HERE / "runs" / "hybrid30_flow_21f_price004_multiseed_20261120" /
        "evaluation")
SOURCE = BASE / "validation_timeline.csv"
OUT = BASE / "figures_seed10_price004"
EPISODES = (
    "afternoon_A_allPPE_outbound_900_1200",
    "afternoon_A_allPPE_return_0_210",
    "afternoon_A_allPPE_return_990_1500",
)
SEEDS = (101, 102, 103)
PRICE = .04


def rows():
    with SOURCE.open(encoding="utf-8", newline="") as stream:
        data = list(csv.DictReader(stream))
    if not data or any(row["split"] != "validation" for row in data):
        raise ValueError("Expected saved validation-only timeline")
    return data


def frame_index(key):
    return int(key.rsplit(":", 1)[1])


def episode_plot(episode, data):
    selected = [row for row in data if row["episode"] == episode]
    by_route = defaultdict(dict)
    for row in selected:
        key = (int(row["latency_seed"]), row["decision_key"])
        route = row["controller"]
        if route in by_route[key]:
            raise ValueError(f"Duplicate row: {episode} {key} {route}")
        by_route[key][route] = row
    indices = sorted({frame_index(key[1]) for key in by_route})
    if len(by_route) != len(indices) * len(SEEDS):
        raise ValueError(f"Incomplete decision/latency grid: {episode}")

    action = np.zeros((len(SEEDS), len(indices)), dtype=int)
    probability = np.zeros_like(action, dtype=float)
    area = np.zeros_like(action, dtype=float)
    advantage = np.zeros_like(action, dtype=float)
    for i, seed in enumerate(SEEDS):
        for j, index in enumerate(indices):
            key = (seed, episode.rsplit("_", 2)[0] + f":{index}")
            group = by_route[key]
            if not {"price004_seed10", "always_local", "always_remote"}.issubset(group):
                raise ValueError(f"Missing controller: {key} {set(group)}")
            agent, local, remote = (group[name] for name in (
                "price004_seed10", "always_local", "always_remote"))
            if len({r["evaluation_key"] for r in group.values()}) != 1:
                raise ValueError(f"Mismatched evaluation keys: {key}")
            action[i, j] = int(agent["action"] == "REMOTE")
            probability[i, j] = float(agent["p_remote"])
            area[i, j] = float(local["person_area"])
            advantage[i, j] = (float(remote["visible_macro_f1"]) -
                               float(local["visible_macro_f1"]) - PRICE)

    plt.rcParams.update({"font.size": 10})
    fig, axes = plt.subplots(4, 1, figsize=(11.8, 8.4), sharex=True,
                             gridspec_kw={"height_ratios": [1.0, 1.4, 1.2, 1.5]})
    fig.subplots_adjust(left=.11, right=.985, top=.91, bottom=.13, hspace=.20)
    fig.suptitle(episode.replace("_", " "), fontsize=13)
    colors = {0: "#277da1", 1: "#e18b30"}

    # Each square is an actual decision interval, not an invented 30-FPS label.
    for i, seed in enumerate(SEEDS):
        for j, x in enumerate(indices):
            axes[0].scatter(x, i, marker="s", s=85, c=colors[action[i, j]],
                            edgecolors="none")
    axes[0].set_yticks(range(len(SEEDS)), [f"latenza {s}" for s in SEEDS])
    axes[0].set_ylim(-.55, len(SEEDS)+.65)
    axes[0].set_ylabel("Scelta")
    axes[0].plot([], [], "s", color=colors[0], label="LOCAL")
    axes[0].plot([], [], "s", color=colors[1], label="REMOTE")
    axes[0].legend(loc="upper right", ncol=2, frameon=False)

    for i, seed in enumerate(SEEDS):
        axes[1].plot(indices, probability[i], marker=".", linewidth=1.3,
                     alpha=.85, label=str(seed))
    axes[1].axhline(.5, color="0.35", linestyle="--", linewidth=.9)
    axes[1].set_ylabel("P(REMOTE)")
    axes[1].set_ylim(-.04, 1.04)
    axes[1].legend(title="Seed latenza", loc="best", ncol=3, frameon=False,
                   fontsize=8, title_fontsize=8)

    axes[2].plot(indices, area.mean(axis=0), color="#577a3a", marker=".")
    axes[2].fill_between(indices, area.min(axis=0), area.max(axis=0),
                         color="#577a3a", alpha=.18)
    axes[2].set_ylabel("Area persona\nLOCAL")
    axes[2].set_ylim(bottom=0)

    mean_gain = advantage.mean(axis=0)
    axes[3].axhline(0, color="0.35", linewidth=.9)
    axes[3].vlines(indices, advantage.min(axis=0), advantage.max(axis=0),
                   color="0.5", alpha=.65, linewidth=2)
    axes[3].scatter(indices, mean_gain, c=np.where(mean_gain > 0, "#4c8c69", "#bc5f5f"),
                    s=35, zorder=3)
    axes[3].set_ylabel("Vantaggio netto\nremoto statico")
    axes[3].set_xlabel("Indice frame sorgente (30 frame ≈ 1 s)")
    for ax in axes:
        ax.grid(axis="x", color="0.85", linewidth=.5)
        ax.set_xlim(min(indices)-10, max(indices)+10)
    fig.text(.11, .045,
             "Validation già riutilizzata; punti = decisioni ~1 Hz. Vantaggio statico retrospettivo, non osservato dalla policy.",
             fontsize=8, color="0.35")
    output = OUT / f"{episode}_policy_seed10_price004.png"
    fig.savefig(output, dpi=160)
    plt.close(fig)
    return output


def main():
    data = rows()
    OUT.mkdir(exist_ok=True)
    for episode in EPISODES:
        print(episode_plot(episode, data))


if __name__ == "__main__":
    main()
