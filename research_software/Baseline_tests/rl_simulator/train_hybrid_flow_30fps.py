"""Exploratory RecurrentPPO fit in the 30 FPS replay with causal LK overlay.

Frozen train/validation split, PRICE and PPO architecture from the preceding
no-flow pilot. Test videos are not loaded. Checkpoints are saved during fit.
"""

from __future__ import annotations

import argparse
import csv
import json
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import torch
from sb3_contrib import RecurrentPPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.logger import configure
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from evaluate_sparse_flow_hybrid30 import image_paths
from flow_training_utils import EpisodeGrayCache
from hybrid_flow_env import HybridFlowEpisodePoolEnv, HybridFlowReplayCore
from quality_env import LOCAL, REMOTE
from train_hybrid_30fps import (EVAL_SEEDS, HERE, TRAIN_NAMES, TRAIN_ROOT,
                                 VALIDATION_ROOTS, VAL_NAMES, episodes,
                                 load_data)


class ProgressAndCheckpoint(BaseCallback):
    def __init__(self, run, interval=4096):
        super().__init__()
        self.run = run
        self.interval = interval
        self.start = time.perf_counter()

    def _on_step(self):
        if self.num_timesteps % self.interval == 0:
            self.model.save(str(self.run / "recurrent_ppo_latest"))
            self.training_env.save(str(self.run / "vecnormalize_latest.pkl"))
            elapsed = time.perf_counter()-self.start
            print("CHECKPOINT", self.num_timesteps, "elapsed_s", round(elapsed, 1),
                  "steps_per_s", round(self.num_timesteps/elapsed, 2), flush=True)
        return True


def evaluate(episode, profiles, cache, price, seed, controller, model, normalizer):
    core = HybridFlowReplayCore(episode.pts_ms, episode.available,
                                episode.decision_indices, *profiles,
                                cache.provider(episode), price, seed)
    obs, _ = core.reset(seed)
    state, first = None, True
    rows = []
    while True:
        if controller == "always_local":
            action = LOCAL
        elif controller == "always_remote":
            action = REMOTE
        else:
            normalized = normalizer(np.asarray(obs, dtype=np.float32)[None, :])[0]
            predicted, state = model.predict(normalized, state=state,
                                             episode_start=np.array([first], dtype=bool),
                                             deterministic=True)
            action = int(np.asarray(predicted).item())
        before = obs
        obs, reward, done, info = core.step(action)
        rows.append({"episode": episode.video_id, "latency_seed": seed,
                     "controller": controller,
                     "decision_key": info["decision_frame_key"],
                     "evaluation_key": info["evaluation_frame_key"],
                     "action": "REMOTE" if action == REMOTE else "LOCAL",
                     "observed_person_area": before[9],
                     "visible_source_key": info["visible_source_key"],
                     "visible_source_route": info["visible_source_route"],
                     "visible_source_age_ms": info["visible_source_age_ms"],
                     "visible_macro_f1": info["visible_macro_f1"],
                     "remote_interval_price": info["remote_interval_price"],
                     "reward": reward,
                     "admitted_local": info["admitted_local_in_interval"],
                     "admitted_remote": info["admitted_remote_in_interval"]})
        first = False
        if done:
            break
    return rows, core.flow_diagnostics


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=10)
    parser.add_argument("--price", type=float, default=.07)
    parser.add_argument("--timesteps", type=int, default=32768)
    args = parser.parse_args()
    if not np.isfinite(args.price) or args.price < 0 or args.timesteps <= 0:
        parser.error("Price must be finite/nonnegative and timesteps positive")
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    train = episodes((TRAIN_ROOT,), TRAIN_NAMES, "train")
    validation = episodes(VALIDATION_ROOTS, VAL_NAMES, "val")
    if len(train) != 5 or len(validation) != 3 or sum(len(ep.available) for ep in train) != 2135:
        raise ValueError("Unexpected train/validation episode inventory")
    _, _, local_profile, remote_profile = load_data()
    profiles = (local_profile, remote_profile)
    root = HERE / "runs" / ("hybrid30_flow_seed" + str(args.seed) + "_" +
                             datetime.now().strftime("%Y%m%d_%H%M%S"))
    root.mkdir(parents=True, exist_ok=False)
    protocol = {"train_episodes": [{"id": ep.video_id, "camera_frames": len(ep.pts_ms),
                                    "annotated_decisions": len(ep.decision_indices)} for ep in train],
                "validation_episodes": [ep.video_id for ep in validation],
                "test_videos_used": [], "seed": args.seed,
                "eval_latency_seeds": EVAL_SEEDS, "price_per_remote_interval": args.price,
                "timesteps": args.timesteps,
                "reward": "next annotated frame visible macro-F1@IoU0.5 minus remote interval price",
                "tracker": {"algorithm": "causal incremental batched Lucas-Kanade",
                            "ring_capacity_frames": 48, "gray_scale": .5,
                            "device_step_ms_median": 4.02, "device_setup_ms_median": .85,
                            "delay_model": "setup + ceil(network_delay/frame_period)*step"},
                "architecture": "RecurrentPPO MlpLstmPolicy LSTM32 pi/vf[32]",
                "normalization": "train-only obs/reward; frozen obs and raw reward for validation"}
    (root / "protocol.json").write_text(json.dumps(protocol, indent=2), encoding="utf-8")
    print("RUN_ROOT", root, flush=True)
    train_cache = EpisodeGrayCache(image_paths((TRAIN_ROOT,)))
    env = VecNormalize(DummyVecEnv([lambda: HybridFlowEpisodePoolEnv(
        train, *profiles, train_cache.provider, args.price, args.seed)]),
        norm_obs=True, norm_reward=True, gamma=.99)
    model = RecurrentPPO("MlpLstmPolicy", env, device="cpu", seed=args.seed,
                         verbose=0, n_steps=128, batch_size=128, n_epochs=5,
                         learning_rate=3e-4, gamma=.99, ent_coef=.01,
                         policy_kwargs={"lstm_hidden_size": 32,
                                        "net_arch": {"pi": [32], "vf": [32]}})
    model.set_logger(configure(str(root), ["csv"]))
    model.learn(total_timesteps=args.timesteps, log_interval=8,
                callback=ProgressAndCheckpoint(root), progress_bar=False)
    model.save(str(root / "recurrent_ppo"))
    env.save(str(root / "vecnormalize.pkl"))
    print("FIT_COMPLETE", root, "cache_MiB", round(train_cache.nbytes/2**20, 1),
          flush=True)
    env.training, env.norm_reward = False, False
    val_cache = EpisodeGrayCache(image_paths(VALIDATION_ROOTS))
    all_rows, diagnostics = [], []
    for ep in validation:
        for seed in EVAL_SEEDS:
            for controller in ("always_local", "always_remote", "recurrent_ppo"):
                rows, diag = evaluate(ep, profiles, val_cache, args.price, seed,
                                      controller, model, env.normalize_obs)
                all_rows.extend(rows)
                diagnostics.append({"episode": ep.video_id, "seed": seed,
                                    "controller": controller,
                                    "remote_arrivals": diag["remote_arrivals"],
                                    "expired": diag["expired"],
                                    "tracker_tick_count": len(diag["tick_wall_ms"])})
                print("VALIDATION", ep.video_id, seed, controller,
                      "reward", round(sum(row["reward"] for row in rows), 3),
                      "remote_intervals", sum(row["action"] == "REMOTE" for row in rows),
                      "switches", sum(a["action"] != b["action"]
                                      for a, b in zip(rows, rows[1:])), flush=True)
    for name, rows in (("validation_timeline.csv", all_rows),
                       ("validation_diagnostics.csv", diagnostics)):
        with (root / name).open("w", encoding="utf-8", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)
    print("COMPLETE", root, "validation_cache_MiB",
          round(val_cache.nbytes/2**20, 1), flush=True)


if __name__ == "__main__":
    main()
