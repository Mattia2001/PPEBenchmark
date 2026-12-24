"""Plot the frozen one-shot test without changing its policy or replay.

Person area comes from retrospective ground truth only for visual context; it
was never supplied to the agent. The three traces are latency seeds for one
trained policy, not independent policy-training runs.
"""

from __future__ import annotations

import csv
import json
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from evaluate_final_test_one_shot import CORPUS, DEST, PRICE, ROUTES, TEST_IDS
from train_hybrid_30fps import EVAL_SEEDS


COLORS = ("#17649a", "#c77732", "#398257")
TITLES = {
    "morning_A_allPPE_outbound": "Mattina A · allontanamento · tutti i DPI",
    "morning_A_allPPE_return": "Mattina A · avvicinamento · tutti i DPI",
    "afternoon_B_allPPE_outbound": "Pomeriggio B · allontanamento · tutti i DPI",
    "afternoon_A_noGloves": "Pomeriggio A · andata e ritorno · senza guanti",
}


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def frame_number(key: str) -> int:
    return int(key.rsplit(":", 1)[1])


def check_complete(timeline: list[dict[str, str]], summary: list[dict[str, str]]) -> None:
    protocol = json.loads((DEST / "protocol.json").read_text(encoding="utf-8"))
    if (protocol["split"] != "test" or tuple(protocol["video_ids"]) != TEST_IDS
            or tuple(protocol["controllers"]) != ROUTES
            or tuple(protocol["latency_seeds"]) != EVAL_SEEDS
            or protocol["price"] != PRICE):
        raise ValueError("Not the frozen complete one-shot protocol")
    if len(summary) != len(TEST_IDS) * len(EVAL_SEEDS) * len(ROUTES):
        raise ValueError("Incomplete summary grid")
    expected_total = 0
    for video in TEST_IDS:
        corpus = CORPUS / video
        # The first annotated frame starts the forced-LOCAL interval; the last
        # is its predecessor's scoring target, not an agent decision.
        decisions = sum(row["annotated"].lower() == "true"
                        for row in read_csv(corpus / "frames.csv")) - 2
        for seed in EVAL_SEEDS:
            for controller in ROUTES:
                group = [row for row in timeline if row["video"] == video
                         and int(row["latency_seed"]) == seed
                         and row["controller"] == controller]
                if len(group) != decisions or len({r["decision_key"] for r in group}) != decisions:
                    raise ValueError(f"Incomplete timeline: {video} {seed} {controller}")
                expected_total += decisions
    if len(timeline) != expected_total:
        raise ValueError("Unexpected extra timeline rows")


def video_context(video: str):
    root = CORPUS / video
    frames = read_csv(root / "frames.csv")
    pts = {row["frame_key"]: float(row["pts_seconds"]) for row in frames}
    person_area = defaultdict(list)
    for row in read_csv(root / "ground_truth_boxes.csv"):
        if row["label"] == "person":
            area = ((float(row["xbr"]) - float(row["xtl"]))
                    * (float(row["ybr"]) - float(row["ytl"]))
                    / (float(row["width"]) * float(row["height"])) * 100)
            person_area[row["frame_key"]].append(area)
    gt_keys = sorted(person_area, key=frame_number)
    if not gt_keys:
        raise ValueError(f"No person GT: {video}")
    return pts, [pts[key] for key in gt_keys], [max(person_area[key]) for key in gt_keys]


def plot_policy(video: str, timeline: list[dict[str, str]], out: Path) -> None:
    pts, gt_t, gt_area = video_context(video)
    traces = {}
    for seed in EVAL_SEEDS:
        rows = sorted((row for row in timeline if row["video"] == video
                       and row["controller"] == "price004_seed10"
                       and int(row["latency_seed"]) == seed),
                      key=lambda row: frame_number(row["decision_key"]))
        if any(row["action"] not in ("LOCAL", "REMOTE") for row in rows):
            raise ValueError("Unknown action")
        traces[seed] = (np.array([pts[row["decision_key"]] for row in rows]),
                        np.array([float(row["p_remote"]) for row in rows]),
                        np.array([int(row["action"] == "REMOTE") for row in rows]))

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10})
    fig, axes = plt.subplots(3, 1, figsize=(12.2, 7.8), sharex=True,
                             gridspec_kw={"height_ratios": [1, 1.25, 1]})
    fig.subplots_adjust(left=.115, right=.98, top=.88, bottom=.13, hspace=.18)
    fig.suptitle(TITLES[video], x=.115, ha="left", fontsize=16, fontweight="medium")
    fig.text(.115, .912, "Test sigillato · policy 21 feature · PRICE 0,040 · un solo checkpoint",
             fontsize=10, color="#4d5962")
    axes[0].plot(gt_t, gt_area, color="#536a7a", lw=2.0, marker=".", ms=4)
    axes[0].set_ylabel("Area persona GT\n(% immagine)")
    axes[0].set_ylim(bottom=0)

    axes[1].axhline(.5, color="#6e7780", lw=1, ls="--", label="soglia 0,5")
    for seed, color in zip(EVAL_SEEDS, COLORS):
        t, p, _ = traces[seed]
        axes[1].plot(t, p, color=color, lw=1.8, marker="o", ms=2.6,
                     label=f"latenza {seed}")
    axes[1].set_ylabel("P(REMOTE)")
    axes[1].set_ylim(-.05, 1.05)
    axes[1].legend(loc="best", ncol=4, frameon=False, fontsize=9)

    end = max(pts.values())
    for seed, color, offset in zip(EVAL_SEEDS, COLORS, (-.055, 0, .055)):
        t, _, route = traces[seed]
        axes[2].step(np.append(t, end), np.append(route, route[-1]) + offset,
                     where="post", color=color, lw=2.2, label=f"latenza {seed}")
    axes[2].set_yticks([0, 1], ["LOCAL", "REMOTE"])
    axes[2].set_ylim(-.17, 1.17)
    axes[2].set_ylabel("Percorso scelto")
    axes[2].set_xlabel("Tempo del video (s)")

    for ax in axes:
        ax.grid(axis="x", color="#d8dde1", lw=.7)
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_xlim(0, end)
    fig.text(.115, .055, "Decisioni ~1 Hz, camera ~30 FPS. Area da GT: contesto retrospettivo, non input dell'agente. "
             "Tre seed di latenza, non tre agenti.", fontsize=8.5, color="#4d5962")
    for suffix in ("png", "svg"):
        fig.savefig(out / f"policy_{video}.{suffix}", dpi=190)
    plt.close(fig)


def plot_reward_comparison(summary: list[dict[str, str]], out: Path) -> None:
    index = {(row["video"], int(row["latency_seed"]), row["controller"]): row
             for row in summary}
    if len(index) != len(summary):
        raise ValueError("Duplicate summary row")
    labels = ["Mattina A\nandata", "Mattina A\nritorno", "Pomeriggio B\nandata",
              "Pomeriggio A\nsenza guanti", "Aggregato\npesato"]
    comparisons = (("always_local", "vs sempre LOCAL", "#17649a", -.13),
                   ("always_remote", "vs sempre REMOTE", "#c77732", .13))
    fig, ax = plt.subplots(figsize=(11.6, 5.7))
    fig.subplots_adjust(left=.105, right=.98, top=.85, bottom=.22)
    fig.suptitle("Reward del candidato rispetto alle baseline", x=.105, ha="left",
                 fontsize=16, fontweight="medium")
    fig.text(.105, .89, "Macro-F1 visibile − prezzo REMOTE per intervallo · test one-shot",
             fontsize=10, color="#4d5962")
    for baseline, label, color, offset in comparisons:
        for j, video in enumerate((*TEST_IDS, "aggregate")):
            values = []
            for seed in EVAL_SEEDS:
                def mean(route):
                    if video == "aggregate":
                        rows = [index[(name, seed, route)] for name in TEST_IDS]
                        return sum(float(r["reward_sum"]) for r in rows) / sum(
                            int(r["decisions"]) for r in rows)
                    return float(index[(video, seed, route)]["reward_mean"])
                values.append(mean("price004_seed10") - mean(baseline))
            x = j + offset
            ax.vlines(x, min(values), max(values), color=color, lw=2.2, alpha=.75)
            ax.scatter(x, np.mean(values), color=color, s=58, zorder=3,
                       label=label if j == 0 else None)
    ax.axhline(0, color="#65717a", lw=1)
    ax.set_xticks(range(len(labels)), labels)
    ax.set_ylabel("Δ reward media per intervallo")
    ax.grid(axis="y", color="#d8dde1", lw=.7)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, loc="best")
    fig.text(.105, .075, "Punto = media di 3 seed di latenza; segmento = minimo–massimo. "
             "L'aggregato pesa ogni video per numero di decisioni. Non sono repliche indipendenti del dataset.",
             fontsize=8.5, color="#4d5962")
    for suffix in ("png", "svg"):
        fig.savefig(out / f"reward_vs_baselines.{suffix}", dpi=190)
    plt.close(fig)


def main() -> None:
    timeline = read_csv(DEST / "timeline.csv")
    summary = read_csv(DEST / "summary.csv")
    check_complete(timeline, summary)
    out = DEST / "figures"
    out.mkdir(exist_ok=True)
    for video in TEST_IDS:
        plot_policy(video, timeline, out)
        print(out / f"policy_{video}.png", flush=True)
    plot_reward_comparison(summary, out)
    print(out / "reward_vs_baselines.png", flush=True)


if __name__ == "__main__":
    main()
