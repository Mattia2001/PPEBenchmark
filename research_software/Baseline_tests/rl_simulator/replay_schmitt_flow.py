"""Frozen-checkpoint Schmitt controller: select on train, validate once.

No PPO fit, PRICE adjustment, min-dwell, or sealed-test access. The policy's
recurrent state advances using observations from the route actually executed.
"""

import csv
import json
import time
from pathlib import Path

import cv2
import torch
from sb3_contrib import RecurrentPPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from audit_hybrid_flow_policy import RUN
from evaluate_sparse_flow_hybrid30 import image_paths
from flow_training_utils import EpisodeGrayCache
from hybrid_quality_env import HybridQualityEnv
from memoized_box_flow import TrajectoryCache
from quality_env import load_profile
from replay_frozen_threshold_flow import parity, run, summarize, write_csv
from train_hybrid_30fps import (EVAL_SEEDS, HERE, TRAIN_NAMES, TRAIN_ROOT,
                                 VALIDATION_ROOTS, VAL_NAMES, episodes)


ON = (.42, .44, .46)
OFF = (.36, .39, .41)
PAIRS = tuple((on, off) for on in ON for off in OFF if off < on)
BASELINES = ("always_local", "always_remote", .40, .50)
DEST = RUN / "schmitt_replay"


def profiles_from_baselines():
    base = HERE.parent
    local_dir = base / "L — local matrix (before remote)" / "YOLO26n_640_fp32_NPU"
    remote_dir = base / "Remote segment" / "WiFi" / "YOLO26n_960_720p_JPEG80"
    def unique_zip(folder):
        files = sorted(folder.glob("*_analysis.zip"))
        if len(files) != 1:
            raise ValueError(f"Expected one latency archive in {folder}: {files}")
        return files[0]
    return (load_profile(unique_zip(local_dir), "LOCAL", "NPU"),
            load_profile(unique_zip(remote_dir), "REMOTE"))


def summary(rows):
    s = summarize(rows)
    actions = [r["action"] for r in rows]
    s["returned_local"] = int(any(a == "REMOTE" and b == "LOCAL"
                                  for a, b in zip(actions, actions[1:])))
    s["ends_remote"] = int(actions[-1] == "REMOTE")
    return s


def aggregate(rows, controller):
    selected = [r for r in rows if r["controller"] == str(controller)]
    return {"controller": str(controller),
            "reward_per_decision": sum(r["reward"] for r in selected) /
                                   sum(r["decisions"] for r in selected),
            "remote_share": sum(r["remote_intervals"] for r in selected) /
                            sum(r["decisions"] for r in selected),
            "switches_per_episode": sum(r["switches"] for r in selected)/len(selected),
            "return_to_local_episodes": sum(r["returned_local"] for r in selected),
            "episodes": len(selected)}


def main():
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    if DEST.exists():
        raise FileExistsError(f"Refusing to overwrite completed/partial run: {DEST}")
    DEST.mkdir()
    train = episodes((TRAIN_ROOT,), TRAIN_NAMES, "train")
    profiles = profiles_from_baselines()
    price = float(json.loads((RUN / "protocol.json").read_text(encoding="utf-8"))[
        "price_per_remote_interval"])
    if price != .07:
        raise ValueError("This experiment freezes PRICE=0.07")
    first = train[0]
    dummy = DummyVecEnv([lambda: HybridQualityEnv(first.pts_ms, first.available,
                                                  first.decision_indices, *profiles,
                                                  price=price, seed=10)])
    normalizer = VecNormalize.load(str(RUN / "vecnormalize.pkl"), dummy)
    normalizer.training = False
    normalizer.norm_reward = False
    model = RecurrentPPO.load(str(RUN / "recurrent_ppo"), device="cpu")
    model.policy.set_training_mode(False)
    controllers = (*BASELINES, *PAIRS)
    print("TRAIN", len(train), "episodes", "pairs", PAIRS, flush=True)
    gray = EpisodeGrayCache(image_paths((TRAIN_ROOT,)))
    timeline, score = [], []
    for ep in train:
        provider = gray.provider(ep)
        cache = TrajectoryCache(ep, provider)
        start = time.perf_counter()
        parity(ep, profiles, provider, price, EVAL_SEEDS[0], model.policy,
               normalizer, cache)
        for seed in EVAL_SEEDS:
            for controller in controllers:
                rows = run(ep, profiles, provider, price, seed, model.policy,
                           normalizer, cache, controller)
                timeline.extend(rows)
                score.append({"episode": ep.video_id, "latency_seed": seed,
                              "controller": str(controller), **summary(rows)})
        print("TRAIN_DONE", ep.video_id, "seconds", round(time.perf_counter()-start, 1),
              "cache_results", cache.calculated, flush=True)
        gray.episodes.pop(ep.video_id, None)
    write_csv(DEST / "train_timeline.csv", timeline)
    write_csv(DEST / "train_summary.csv", score)
    aggregate_train = [aggregate(score, item) for item in controllers]
    write_csv(DEST / "train_controller_summary.csv", aggregate_train)
    local_reward = next(r["reward_per_decision"] for r in aggregate_train
                        if r["controller"] == "always_local")
    eligible = [r for r in aggregate_train if r["controller"] in {str(x) for x in PAIRS}
                and r["reward_per_decision"] >= local_reward
                and r["switches_per_episode"] <= 2.0
                and .05 <= r["remote_share"] <= .60]
    chosen = max(eligible, key=lambda r: (r["reward_per_decision"],
                                          -r["switches_per_episode"],
                                          r["controller"])) if eligible else None
    protocol = {"checkpoint": str(RUN), "price_per_interval": price,
                "candidate_pairs": PAIRS, "baseline_controllers": BASELINES,
                "selection_rule": "train-only: reward >= always-local, mean switches <= 2 per episode, remote share 5-60%; then maximum mean raw reward/decision; ties fewer switches",
                "chosen": chosen, "train_scores": aggregate_train,
                "validation_used_for_selection": False,
                "min_dwell": None, "model_retrained": False,
                "cache": "RAM-only causal LK, device delay model unchanged"}
    (DEST / "frozen_selection.json").write_text(json.dumps(protocol, indent=2),
                                                 encoding="utf-8")
    print("FROZEN", chosen, flush=True)
    if chosen is None:
        print("NO_ELIGIBLE_SCHMITT; validation not opened", flush=True)
        return
    chosen_pair = next(item for item in PAIRS if str(item) == chosen["controller"])
    validation = episodes(VALIDATION_ROOTS, VAL_NAMES, "val")
    val_gray = EpisodeGrayCache(image_paths(VALIDATION_ROOTS))
    val_timeline, val_score = [], []
    for ep in validation:
        provider = val_gray.provider(ep)
        cache = TrajectoryCache(ep, provider)
        start = time.perf_counter()
        parity(ep, profiles, provider, price, EVAL_SEEDS[0], model.policy,
               normalizer, cache)
        for seed in EVAL_SEEDS:
            for controller in (*BASELINES, chosen_pair):
                rows = run(ep, profiles, provider, price, seed, model.policy,
                           normalizer, cache, controller)
                val_timeline.extend(rows)
                val_score.append({"episode": ep.video_id, "latency_seed": seed,
                                  "controller": str(controller), **summary(rows)})
        print("VALIDATION_DONE", ep.video_id,
              "seconds", round(time.perf_counter()-start, 1), flush=True)
        val_gray.episodes.pop(ep.video_id, None)
    write_csv(DEST / "validation_timeline.csv", val_timeline)
    write_csv(DEST / "validation_summary.csv", val_score)
    print("COMPLETE", DEST, flush=True)


if __name__ == "__main__":
    main()
