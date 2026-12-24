"""Positive control for the existing RecurrentPPO + QualityRoutingEnv pipeline.

Synthetic boxes are deliberately simple. They test whether the training stack
can learn a causal LOCAL -> REMOTE -> LOCAL switch; they are not research data.
No real ground truth, baseline archive, validation video or test video is read.
"""

from __future__ import annotations

import csv
import json
import argparse
from datetime import datetime
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch
from sb3_contrib import RecurrentPPO
from stable_baselines3 import PPO
from stable_baselines3.common.logger import configure
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from pilot_training import EpisodePoolEnv, ReplaySpec, rollout
from quality_env import Frame, LOCAL, REMOTE, Profile, QualityRoutingEnv, quality


PRICE = 0.05
THRESHOLD = 0.09
NEAR_AREA, FAR_AREA = 0.30, 0.02
LENGTH = 80
SEED = 7


def boxes(area):
    """All boxes lie inside the person box, in original pixel coordinates."""
    height = (2 * area) ** 0.5 * 1000
    width = height / 2
    x1, y1 = 500 - width / 2, 100
    person = [x1, y1, x1 + width, y1 + height]
    helmet = [x1 + .32 * width, y1 + .02 * height,
              x1 + .68 * width, y1 + .18 * height]
    vest = [x1 + .15 * width, y1 + .2 * height,
            x1 + .85 * width, y1 + .55 * height]
    gloves = ([x1 + .03 * width, y1 + .42 * height,
               x1 + .18 * width, y1 + .55 * height],
              [x1 + .82 * width, y1 + .42 * height,
               x1 + .97 * width, y1 + .55 * height])
    return [("person", person), ("helmet", helmet), ("safety_vest", vest),
            ("gloves", gloves[0]), ("gloves", gloves[1])]


def episode(name, reverse=False, turn=43, ramp=24, strong_signal=False):
    """Vary turning time; area, rather than absolute time, predicts quality."""
    result = []
    for index in range(LENGTH):
        # Piecewise linear near -> far -> near, or its reverse.
        first_end = max(4, turn - ramp // 2)
        second_start = min(LENGTH - 5, turn + ramp // 2)
        if index <= first_end:
            fraction = index / first_end
        elif index <= second_start:
            fraction = 1.0
        else:
            fraction = (LENGTH - 1 - index) / (LENGTH - 1 - second_start)
        if reverse:
            fraction = 1 - fraction
        area = NEAR_AREA + fraction * (FAR_AREA - NEAR_AREA)
        objects = boxes(area)
        truth = tuple({"label": cls, "box": box} for cls, box in objects)
        detected = tuple({"className": cls, "confidence": .9, "xyxy": box}
                         for cls, box in objects)
        if strong_signal:
            # A deliberately large, symmetric preference margin: near LOCAL
            # scores 1 vs REMOTE .5; far REMOTE scores 1 vs LOCAL .5.
            local = detected if area >= THRESHOLD else detected[0:1] + detected[2:3]
            remote = detected[0:1] + detected[2:3] if area >= THRESHOLD else detected
        else:
            local, remote = (detected if area >= THRESHOLD else detected[:3]), detected
        result.append(Frame(f"{name}:{index}", index * 1000.0, 1000, 1000,
                            truth, local, remote))
    return ReplaySpec(name, tuple(result))


def choose_local(obs, state, episode_start):
    return LOCAL, state


def choose_remote(obs, state, episode_start):
    return REMOTE, state


def choose_area_rule(obs, state, episode_start):
    return (REMOTE if obs[9] < THRESHOLD else LOCAL), state


def changes(rows):
    return [(row["frame_key"], row["requested"]) for previous, row in zip(rows, rows[1:])
            if previous["requested"] != row["requested"]]


class CenterReward(gym.Wrapper):
    """Subtract a constant on each of 79 steps; optimal policy unchanged."""

    def step(self, action):
        observation, reward, terminated, truncated, info = self.env.step(action)
        return observation, reward - 0.75, terminated, truncated, info


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--center-reward", action="store_true")
    parser.add_argument("--strong-signal", action="store_true")
    parser.add_argument("--norm-obs", action="store_true")
    parser.add_argument("--norm-reward", action="store_true")
    parser.add_argument("--feedforward", action="store_true")
    args = parser.parse_args()
    if args.norm_reward and not args.norm_obs:
        parser.error("Reward normalization experiment requires --norm-obs")
    torch.set_num_threads(1)
    train = tuple(episode(f"synthetic_train_{i}", reverse=bool(i % 2),
                          turn=36 + (i % 4) * 4, ramp=18 + (i // 4) * 6,
                          strong_signal=args.strong_signal)
                  for i in range(8))
    validation = (episode("synthetic_val_out_and_back", turn=39, ramp=22,
                          strong_signal=args.strong_signal),
                  episode("synthetic_val_in_and_out", reverse=True, turn=45, ramp=20,
                          strong_signal=args.strong_signal))
    # Both completions are before the next 1 s decision. No network backlog.
    local_profile = Profile((40.0,), (), 0.0)
    remote_profile = Profile((150.0,), (), 0.0)
    for spec in (*train, *validation):
        near = spec.frames[0]
        assert abs(max(quality(near.truth, near.local),
                       quality(near.truth, near.remote)) - 1) < 1e-9
        assert any(quality(frame.truth, frame.remote) - quality(frame.truth, frame.local) > PRICE
                   for frame in spec.frames)
    for spec in validation:
        baseline = [rollout(spec.frames, local_profile, remote_profile, PRICE, 101, choose)[0]["reward"]
                    for choose in (choose_local, choose_remote)]
        oracle = rollout(spec.frames, local_profile, remote_profile, PRICE, 101,
                         choose_area_rule)[0]["reward"]
        assert oracle > max(baseline), (spec.video_id, oracle, baseline)
        print("Preflight", spec.video_id, "best constant", round(max(baseline), 3),
              "causal area rule", round(oracle, 3))
    prefix = ("synthetic_strong_" if args.strong_signal else
              "synthetic_centered_" if args.center_reward else "synthetic_positive_")
    if args.norm_obs:
        prefix += "obsnorm_"
    if args.norm_reward:
        prefix += "rewardnorm_"
    if args.feedforward:
        prefix += "feedforward_"
    run_dir = Path(__file__).resolve().parent / "runs" / (prefix + datetime.now().strftime("%Y%m%d_%H%M%S"))
    run_dir.mkdir(parents=True, exist_ok=False)
    def make_env():
        instance = EpisodePoolEnv(train, local_profile, remote_profile, PRICE, SEED)
        return CenterReward(instance) if args.center_reward else instance

    env = DummyVecEnv([make_env]) if args.norm_obs else make_env()
    if args.norm_obs:
        env = VecNormalize(env, norm_obs=True, norm_reward=args.norm_reward)
    model_class = PPO if args.feedforward else RecurrentPPO
    policy_name = "MlpPolicy" if args.feedforward else "MlpLstmPolicy"
    policy_kwargs = ({"net_arch": {"pi": [32], "vf": [32]}} if args.feedforward else
                     {"lstm_hidden_size": 32, "net_arch": {"pi": [32], "vf": [32]}})
    model = model_class(policy_name, env, device="cpu", seed=SEED, verbose=1,
                        n_steps=128, batch_size=128, n_epochs=5, learning_rate=3e-4,
                        gamma=.99, ent_coef=.01, policy_kwargs=policy_kwargs)
    model.set_logger(configure(str(run_dir), ["stdout", "csv"]))
    model.learn(total_timesteps=32768, log_interval=8)
    model.save(str(run_dir / "recurrent_ppo"))
    if args.norm_obs:
        env.save(str(run_dir / "vecnormalize.pkl"))
        env.training = False  # Freeze train-only statistics before held-out validation.
        env.norm_reward = False

    def choose_agent(obs, state, episode_start):
        if args.norm_obs:
            obs = env.normalize_obs(np.asarray(obs, dtype=np.float32)[None, :])[0]
        action, next_state = model.predict(
            obs, state=state, episode_start=np.array([episode_start], dtype=bool),
            deterministic=True)
        return int(np.asarray(action).item()), next_state

    controllers = {"always_local": choose_local, "always_remote": choose_remote,
                   "area_rule": choose_area_rule, "recurrent_ppo": choose_agent}
    summaries = []
    for spec in validation:
        print("VALIDATION", spec.video_id)
        for name, controller in controllers.items():
            summary, rows = rollout(spec.frames, local_profile, remote_profile,
                                    PRICE, seed=101, choose_action=controller)
            summaries.append({"video": spec.video_id, "controller": name, **summary})
            print(name, "reward", round(summary["reward"], 3), "remote",
                  summary["remote_requests"], "changes", changes(rows))
            with (run_dir / f"{spec.video_id}_{name}.csv").open("w", newline="", encoding="utf-8") as handle:
                writer = csv.DictWriter(handle, fieldnames=rows[0].keys())
                writer.writeheader()
                writer.writerows(rows)
    with (run_dir / "validation_summary.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=summaries[0].keys())
        writer.writeheader()
        writer.writerows(summaries)
    (run_dir / "manifest.json").write_text(json.dumps({
        "purpose": "synthetic positive control, not deployment",
        "train_video_ids": [spec.video_id for spec in train],
        "validation_video_ids": [spec.video_id for spec in validation],
        "price": PRICE, "threshold": THRESHOLD, "seed": SEED,
        "timesteps": model.num_timesteps,
        "local_ms": 40, "remote_ms": 150,
        "reward_centered_by": 0.75 if args.center_reward else 0.0,
        "strong_signal": args.strong_signal,
        "norm_obs": args.norm_obs, "norm_reward_train": args.norm_reward,
        "feedforward": args.feedforward,
    }, indent=2), encoding="utf-8")
    print("Saved:", run_dir)


if __name__ == "__main__":
    main()
