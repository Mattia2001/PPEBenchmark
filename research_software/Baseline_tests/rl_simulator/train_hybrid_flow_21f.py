"""Controlled 21-feature fit: remove only last_action_remote from 22f replay.

Training episodes, latency profiles, PPO hyperparameters, budget, and
VecNormalize settings match the 2026-11-19 reference. PRICE and seed are
explicit run parameters. A verified RAM-only LK trajectory cache changes wall
time, not simulated device latency. Validation/test data are not loaded here.
"""

import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from sb3_contrib import RecurrentPPO
from stable_baselines3.common.logger import configure
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from evaluate_sparse_flow_hybrid30 import image_paths
from flow_training_utils import EpisodeGrayCache
from hybrid_flow_env import HybridFlowEpisodePoolEnv
from memoized_box_flow import TrajectoryCache
from observation_ablation import (DropLastActionRemote, FEATURES_21F,
                                  DROP_LAST_ACTION)
from replay_schmitt_flow import profiles_from_baselines
from train_hybrid_30fps import TRAIN_NAMES, TRAIN_ROOT, episodes
from train_hybrid_flow_30fps import ProgressAndCheckpoint


REFERENCE = Path(__file__).resolve().parent / "runs" / "hybrid30_flow_seed10_20261119_121047"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=10)
    parser.add_argument("--price", type=float, default=.07)
    parser.add_argument("--timesteps", type=int, default=32768)
    args = parser.parse_args()
    if args.seed not in (10, 20, 30) or args.price not in (.04, .07) or args.timesteps != 32768:
        parser.error("Controlled runs allow seeds 10/20/30, PRICE .04/.07, 32768 timesteps")
    if args.run_dir.exists() and any(p.name != "fit.log" for p in args.run_dir.iterdir()):
        parser.error(f"Run directory must contain at most fit.log: {args.run_dir}")
    args.run_dir.mkdir(parents=True, exist_ok=True)
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    start = time.perf_counter()
    train = episodes((TRAIN_ROOT,), TRAIN_NAMES, "train")
    if len(train) != 5 or sum(len(ep.available) for ep in train) != 2135:
        raise ValueError("Unexpected dense train inventory")
    profiles = profiles_from_baselines()
    gray_cache = EpisodeGrayCache(image_paths((TRAIN_ROOT,)))
    trajectory_caches = {}

    def tracker_factory(episode, provider):
        cache = TrajectoryCache(episode, provider)
        trajectory_caches[episode.video_id] = cache
        return cache.factory

    env = VecNormalize(DummyVecEnv([lambda: DropLastActionRemote(
        HybridFlowEpisodePoolEnv(train, *profiles, gray_cache.provider,
                                 args.price, args.seed,
                                 trajectory_cache_factory=tracker_factory))]),
        norm_obs=True, norm_reward=True, gamma=.99)
    if env.observation_space.shape != (21,):
        raise AssertionError("Expected 21-feature normalized environment")
    baseline = json.loads((REFERENCE / "protocol.json").read_text(encoding="utf-8"))
    if (baseline["seed"], baseline["timesteps"],
            baseline["price_per_remote_interval"]) != (10, 32768, .07):
        raise ValueError("Reference protocol no longer matches this ablation")
    protocol = {
        "experiment": "21f_drop_last_action_remote_only",
        "reference_22f": str(REFERENCE), "seed": args.seed,
        "price_per_remote_interval": args.price, "timesteps": args.timesteps,
        "train_episodes": baseline["train_episodes"], "test_videos_used": [],
        "validation_used_during_fit": False,
        "dropped_raw_feature_index": DROP_LAST_ACTION,
        "dropped_raw_feature_name": "last_action_remote",
        "observation_features": FEATURES_21F,
        "hyperparameters": {"algorithm": "RecurrentPPO", "policy": "MlpLstmPolicy",
                            "device": "cpu", "n_steps": 128, "batch_size": 128,
                            "n_epochs": 5, "learning_rate": 3e-4, "gamma": .99,
                            "ent_coef": .01,
                            "policy_kwargs": {"lstm_hidden_size": 32,
                                              "net_arch": {"pi": [32], "vf": [32]}}},
        "normalization": {"norm_obs": True, "norm_reward": True,
                          "gamma": .99, "statistics": "fit on train from scratch"},
        "tracker": baseline["tracker"],
        "lk_cache": "verified RAM-only trajectory memoization; modeled processing delay unchanged",
        "reward": baseline["reward"]}
    (args.run_dir / "protocol.json").write_text(json.dumps(protocol, indent=2),
                                                  encoding="utf-8")
    model = RecurrentPPO(
        "MlpLstmPolicy", env, device="cpu", seed=args.seed, verbose=0,
        n_steps=128, batch_size=128, n_epochs=5, learning_rate=3e-4,
        gamma=.99, ent_coef=.01,
        policy_kwargs={"lstm_hidden_size": 32,
                       "net_arch": {"pi": [32], "vf": [32]}})
    model.set_logger(configure(str(args.run_dir), ["csv"]))
    print("RUN_ROOT", args.run_dir, "OBS", env.observation_space.shape,
          "TRAIN_FRAMES", sum(len(ep.available) for ep in train), flush=True)
    model.learn(total_timesteps=args.timesteps, log_interval=8,
                callback=ProgressAndCheckpoint(args.run_dir), progress_bar=False)
    model.save(str(args.run_dir / "recurrent_ppo"))
    env.save(str(args.run_dir / "vecnormalize.pkl"))
    result = {"elapsed_s": time.perf_counter()-start,
              "gray_cache_MiB": gray_cache.nbytes/2**20,
              "lk_cache_sources": sum(len(c.trajectories) for c in trajectory_caches.values()),
              "lk_cache_results": sum(c.calculated for c in trajectory_caches.values()),
              "completed_timesteps": model.num_timesteps}
    (args.run_dir / "fit_result.json").write_text(json.dumps(result, indent=2),
                                                    encoding="utf-8")
    print("FIT_COMPLETE", args.run_dir, json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
