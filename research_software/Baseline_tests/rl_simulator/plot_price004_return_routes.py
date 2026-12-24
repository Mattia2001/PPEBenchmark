"""Plot frozen seed-10 policy routes on the three reused validation windows.

The three traces are latency-replay seeds 101/102/103, not three independently
trained agents. Read-only analysis of saved validation CSVs; no test access.
"""

from __future__ import annotations

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


HERE = Path(__file__).resolve().parent
BASE = HERE / "runs/hybrid30_flow_21f_price004_multiseed_20261120/evaluation"
SOURCE = BASE / "validation_timeline.csv"
OUT = BASE / "figures_seed10_price004"
EPISODES = {
    "afternoon_A_allPPE_outbound_900_1200": ("Allontanamento: tratto lontano", 9),
    "afternoon_A_allPPE_return_0_210": ("Avvicinamento: tratto iniziale lontano", 6),
    "afternoon_A_allPPE_return_990_1500": ("Avvicinamento: ritorno dal remoto al locale", 16),
}
SEEDS = (101, 102, 103)
COLORS = ("#16649a", "#cf7437", "#39835a")


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def plot_episode(episode: str, title: str, expected_count: int,
                 rows: list[dict[str, str]], pts: dict[str, float]) -> None:
    video = episode.rsplit("_", 2)[0]
    traces = {}
    for seed in SEEDS:
        selected = [r for r in rows if r["episode"] == episode
                    and r["controller"] == "price004_seed10"
                    and int(r["latency_seed"]) == seed]
        selected.sort(key=lambda r: int(r["decision_key"].rsplit(":", 1)[1]))
        keys = [r["decision_key"] for r in selected]
        if (len(selected) != expected_count or len(set(keys)) != expected_count
                or any(key not in pts or not key.startswith(video + ":") for key in keys)):
            raise ValueError(f"Incomplete or mismatched return timeline for latency seed {seed}")
        t = np.array([pts[key] for key in keys])
        p = np.array([float(r["p_remote"]) for r in selected])
        route = np.array([int(r["action"] == "REMOTE") for r in selected])
        if any(r["action"] not in ("LOCAL", "REMOTE") for r in selected):
            raise ValueError("Unexpected route label")
        traces[seed] = (t, p, route)

    areas = {}
    for seed in SEEDS:
        selected = [r for r in rows if r["episode"] == episode
                    and r["controller"] == "always_local"
                    and int(r["latency_seed"]) == seed]
        areas[seed] = {r["decision_key"]: float(r["person_area"]) * 100 for r in selected}
        if len(areas[seed]) != expected_count:
            raise ValueError("Incomplete observed-person area series")
    keys = sorted(areas[SEEDS[0]], key=lambda key: int(key.rsplit(":", 1)[1]))
    x_area = np.array([pts[key] for key in keys])
    values = np.array([[areas[seed][key] for key in keys] for seed in SEEDS])

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11})
    fig, axes = plt.subplots(3, 1, figsize=(12.2, 8.0), sharex=True,
                             gridspec_kw={"height_ratios": [1.0, 1.35, 1.3]})
    fig.subplots_adjust(left=.105, right=.985, top=.875, bottom=.14, hspace=.17)
    fig.suptitle(title, x=.105, ha="left",
                 fontsize=17, weight="medium")
    fig.text(.105, .908,
             "Validation pomeridiana A · policy 21 feature, PRICE 0,040, training seed 10",
             fontsize=10, color="#4e5962")

    axes[0].plot(x_area, values.mean(axis=0), color="#556b82", lw=2.1)
    axes[0].fill_between(x_area, values.min(axis=0), values.max(axis=0),
                         color="#556b82", alpha=.13, lw=0)
    axes[0].set_ylabel("Area persona\nosservata (%)")
    axes[0].set_ylim(bottom=0)

    axes[1].axhline(.5, color="#65717a", lw=1.0, ls="--", zorder=0)
    for seed, color in zip(SEEDS, COLORS):
        t, p, _ = traces[seed]
        axes[1].plot(t, p, color=color, lw=2.0, marker="o", ms=3.5,
                     label=f"latenza {seed}")
    axes[1].set_ylabel("P(REMOTE)")
    axes[1].set_ylim(-.06, 1.06)
    legend_location = "upper right" if episode.endswith("990_1500") else "lower right"
    axes[1].legend(loc=legend_location, ncol=3, frameon=False, fontsize=9,
                   title="Seed del replay", title_fontsize=9)

    offsets = (-.055, 0, .055)
    last_frame = int(episode.rsplit("_", 1)[1])
    interval_end = pts[f"{video}:{last_frame}"]
    for seed, color, offset in zip(SEEDS, COLORS, offsets):
        t, _, route = traces[seed]
        axes[2].step(np.append(t, interval_end), np.append(route, route[-1]) + offset,
                     where="post", color=color, lw=2.6,
                     label=f"latenza {seed}")
        axes[2].scatter(t, route + offset, s=16, color=color, zorder=3)
    axes[2].axhline(0, color="#aeb7bd", lw=.8, zorder=0)
    axes[2].axhline(1, color="#aeb7bd", lw=.8, zorder=0)
    axes[2].set_yticks([0, 1], ["LOCAL", "REMOTE"])
    axes[2].set_ylim(-.23, 1.23)
    axes[2].set_ylabel("Percorso scelto")
    axes[2].set_xlabel("Tempo nel video (s; timestamp dei frame sorgente)")

    for ax in axes:
        ax.grid(axis="x", color="#d9dee2", lw=.7)
        ax.set_xlim(x_area.min() - .25, interval_end + .25)
        ax.spines[["top", "right"]].set_visible(False)
    fig.text(.105, .065,
             "Decisioni ~1 Hz; gradini = percorso mantenuto fino alla decisione seguente. "
             "Tre seed di latenza, un solo agente addestrato.",
             fontsize=9, color="#4e5962")
    OUT.mkdir(parents=True, exist_ok=True)
    png = OUT / f"{episode}_routes_seed10_price004.png"
    svg = png.with_suffix(".svg")
    fig.savefig(png, dpi=200)
    fig.savefig(svg)
    plt.close(fig)
    print(png)
    print(svg)


def main() -> None:
    rows = read_csv(SOURCE)
    if not rows or any(row["split"] != "validation" for row in rows):
        raise ValueError("Expected saved validation-only timeline")
    pts = {}
    for name in ("quality_transition_windows_v1", "quality_transition_return_extension_v1"):
        path = HERE.parent / "Video_ground_truth" / name / "frames.csv"
        for row in read_csv(path):
            pts[row["frame_key"]] = float(row["pts_seconds"])
    for episode, (title, count) in EPISODES.items():
        plot_episode(episode, title, count, rows, pts)


if __name__ == "__main__":
    main()
