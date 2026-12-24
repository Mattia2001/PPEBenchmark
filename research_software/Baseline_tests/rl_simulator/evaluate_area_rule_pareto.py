"""Train-selected person-area rule for the quality/offload Pareto comparison.

Threshold selection uses only the seven training videos. Ground truth is used
for scoring the candidate thresholds, never as an action-time observation.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

from multiseed_real import load_data
from pilot_training import rollout
from quality_env import LOCAL, REMOTE


PRICES = (0.005, 0.015, 0.03, 0.05, 0.07, 0.08)
THRESHOLDS = (0.01, 0.02, 0.03, 0.04, 0.05, 0.075, 0.10, 0.15, 0.20, 0.30)
EVAL_SEEDS = (101, 102, 103)


def controller(threshold):
    def choose(obs, state, episode_start):
        return (REMOTE if obs[9] <= threshold else LOCAL), state
    return choose


def evaluate(videos, local_profile, remote_profile, price, threshold, eval_seeds):
    records = []
    for video in videos:
        for eval_seed in eval_seeds:
            summary, _ = rollout(video.frames, local_profile, remote_profile,
                                 price, eval_seed, controller(threshold))
            records.append({"video": video.video_id, "eval_seed": eval_seed,
                            "steps": summary["steps"], "reward": summary["reward"],
                            "raw_quality_sum": summary["reward"] +
                                               price * summary["remote_requests"],
                            "remote_requests": summary["remote_requests"],
                            "route_changes": summary["route_changes"]})
    return records


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    train, validation, local_profile, remote_profile = load_data()
    all_results = []
    selection = []
    for price in PRICES:
        candidates = []
        for threshold in THRESHOLDS:
            rows = evaluate(train, local_profile, remote_profile, price,
                            threshold, (101,))
            steps = sum(row["steps"] for row in rows)
            candidates.append({"threshold": threshold,
                               "reward_per_step": sum(row["reward"] for row in rows) / steps,
                               "remote_requests": sum(row["remote_requests"] for row in rows)})
        # A tie is resolved toward less offload, then the smaller threshold.
        best = max(candidates, key=lambda row: (row["reward_per_step"],
                                                -row["remote_requests"],
                                                -row["threshold"]))
        selection.append({"price": price, **best})
        print("TRAIN_SELECTED", price, best, flush=True)
        for row in evaluate(validation, local_profile, remote_profile, price,
                            best["threshold"], EVAL_SEEDS):
            all_results.append({"price": price, "threshold": best["threshold"], **row})
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=all_results[0].keys())
        writer.writeheader()
        writer.writerows(all_results)
    args.output.with_suffix(".selection.json").write_text(
        json.dumps({"selection": selection, "threshold_grid": THRESHOLDS,
                    "test_videos_used": []}, indent=2), encoding="utf-8")
    print("OUTPUT", args.output, flush=True)


if __name__ == "__main__":
    main()
