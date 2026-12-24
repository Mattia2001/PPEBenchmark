"""Evaluate frozen 21f/.040 seeds without selecting by reused validation.

All policies share the same causal 30 FPS + LK replay and latency seeds. Each
policy uses its own train-fitted frozen VecNormalize. The environment's price
is .07 solely to reuse the verified replay helper; price never enters the
observation or latency, and rewards are reported at both .04 and .07 from
visible quality and executed route. Sealed test videos are not opened.
"""

import argparse
import csv
import json
import time
from pathlib import Path

import cv2
import torch

from compare_hybrid_flow_21f_22f import load_agent, replay, probe_all_local
from evaluate_sparse_flow_hybrid30 import image_paths
from flow_training_utils import EpisodeGrayCache
from memoized_box_flow import TrajectoryCache
from replay_frozen_threshold_flow import write_csv
from replay_schmitt_flow import profiles_from_baselines
from train_hybrid_30fps import (EVAL_SEEDS, TRAIN_NAMES, TRAIN_ROOT,
                                 VALIDATION_ROOTS, VAL_NAMES, episodes)


HERE = Path(__file__).resolve().parent
ROOT = HERE / "runs" / "hybrid30_flow_21f_price004_multiseed_20261120"
OLD = HERE / "runs" / "hybrid30_flow_21f_seed10_20261120"
DEST = ROOT / "evaluation"
LABELS = ("price004_seed10", "price004_seed20", "price004_seed30",
          "price007_seed10", "always_local", "always_remote")


def evaluate(split):
    if split == "train":
        pool = episodes((TRAIN_ROOT,), TRAIN_NAMES, "train")
        roots = (TRAIN_ROOT,)
    else:
        pool = episodes(VALIDATION_ROOTS, VAL_NAMES, "val")
        roots = VALIDATION_ROOTS
    profiles = profiles_from_baselines()
    runs = {f"price004_seed{s}": ROOT / f"seed{s}" for s in (10, 20, 30)}
    runs["price007_seed10"] = OLD
    agents = {label: load_agent(run, 21, pool[0], profiles)
              for label, run in runs.items()}
    gray = EpisodeGrayCache(image_paths(roots))
    timeline, probes = [], []
    for ep in pool:
        start = time.perf_counter()
        provider = gray.provider(ep)
        cache = TrajectoryCache(ep, provider)
        for latency_seed in EVAL_SEEDS:
            for label, (policy, normalizer) in agents.items():
                rows = replay(ep, profiles, provider, cache, latency_seed,
                              label, policy, normalizer, 21)
                for row in rows:
                    remote = row["action"] == "REMOTE"
                    quality = row["visible_macro_f1"]
                    row["reward_at_004"] = quality - (.04 if remote else 0.)
                    row["reward_at_007"] = quality - (.07 if remote else 0.)
                    row["split"] = split
                timeline.extend(rows)
                for row in probe_all_local(ep, profiles, provider, cache,
                                           latency_seed, policy, normalizer, 21):
                    probes.append({**row, "split": split, "model": label})
            for label in ("always_local", "always_remote"):
                rows = replay(ep, profiles, provider, cache, latency_seed, label)
                for row in rows:
                    remote = row["action"] == "REMOTE"
                    quality = row["visible_macro_f1"]
                    row["reward_at_004"] = quality - (.04 if remote else 0.)
                    row["reward_at_007"] = quality - (.07 if remote else 0.)
                    row["split"] = split
                timeline.extend(rows)
        print(split.upper(), ep.video_id, "seconds",
              round(time.perf_counter()-start, 1), flush=True)
        gray.episodes.pop(ep.video_id, None)
    write_csv(DEST / f"{split}_timeline.csv", timeline)
    write_csv(DEST / f"{split}_one_step_probe.csv", probes)
    summaries = []
    for ep in pool:
        for latency_seed in EVAL_SEEDS:
            for label in LABELS:
                rows = [r for r in timeline if r["episode"] == ep.video_id and
                        r["latency_seed"] == latency_seed and r["controller"] == label]
                if not rows:
                    raise AssertionError(f"Missing evaluation: {ep.video_id} {latency_seed} {label}")
                switches = sum(a["action"] != b["action"]
                               for a, b in zip(rows, rows[1:]))
                summaries.append({"split": split, "episode": ep.video_id,
                                  "latency_seed": latency_seed, "controller": label,
                                  "decisions": len(rows),
                                  "mean_quality": sum(r["visible_macro_f1"] for r in rows)/len(rows),
                                  "reward_at_004": sum(r["reward_at_004"] for r in rows),
                                  "reward_at_007": sum(r["reward_at_007"] for r in rows),
                                  "remote_intervals": sum(r["action"] == "REMOTE" for r in rows),
                                  "switches": switches,
                                  "returns_local": int(any(a["action"] == "REMOTE" and
                                                           b["action"] == "LOCAL"
                                                           for a, b in zip(rows, rows[1:])))})
    write_csv(DEST / f"{split}_summary.csv", summaries)
    print("SPLIT_COMPLETE", split, "timeline", len(timeline),
          "probes", len(probes), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=("train", "validation"), required=True)
    args = parser.parse_args()
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    DEST.mkdir(exist_ok=True)
    if (DEST / f"{args.split}_summary.csv").exists():
        parser.error(f"Refusing to overwrite {args.split} evaluation")
    if args.split == "validation" and not (DEST / "train_summary.csv").exists():
        parser.error("Train evaluation must complete first")
    for seed in (10, 20, 30):
        result = json.loads((ROOT / f"seed{seed}" / "fit_result.json").read_text(encoding="utf-8"))
        if result["completed_timesteps"] != 32768:
            raise ValueError(f"Incomplete checkpoint for seed {seed}")
    evaluate(args.split)
    protocol = {"models": [*LABELS[:4]], "latency_seeds": EVAL_SEEDS,
                "train_price": .04, "common_evaluation_prices": [.04, .07],
                "static_baselines": ["always_local", "always_remote"],
                "probe": "all-local one-step remote fork; same RNG and pre-observation LSTM state",
                "validation_reused": True, "sealed_test_used": False}
    (DEST / "protocol.json").write_text(json.dumps(protocol, indent=2),
                                          encoding="utf-8")


if __name__ == "__main__":
    main()
