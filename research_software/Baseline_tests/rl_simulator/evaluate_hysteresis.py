"""Frozen 22-feature RecurrentPPO evaluation with scheduler hysteresis.

No model is trained or altered. Each decision uses the current route reported
by the simulator, and the simulator receives the scheduler's effective action.
The LSTM state advances once per observation. Only train/validation videos are
loaded; test videos remain sealed.
"""

from __future__ import annotations

import argparse
import csv
import json
from datetime import datetime
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from sb3_contrib import RecurrentPPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from multiseed_real import load_data
from pilot_training import EpisodePoolEnv
from quality_env import LOCAL, REMOTE, QualityRoutingEnv
from scheduler_smoothing import ProbabilityHysteresis


MARGINS = (0.0, 0.02, 0.05, 0.10)
SEEDS = (10, 20, 30, 40, 50)
EVAL_SEEDS = (101, 102, 103)


def replay(model, normalizer, frames, local_profile, remote_profile, price,
           eval_seed, margin):
    env = QualityRoutingEnv(frames, local_profile, remote_profile, price, eval_seed)
    obs, _ = env.reset(seed=eval_seed)
    policy = model.policy
    states = tuple(torch.zeros(policy.lstm_hidden_state_shape, device=policy.device)
                   for _ in range(2))
    scheduler = ProbabilityHysteresis(margin)
    rows = []
    for index, frame in enumerate(frames[1:]):
        normalized = normalizer.normalize_obs(obs[None, :])
        tensor = torch.as_tensor(normalized, dtype=torch.float32, device=policy.device)
        episode_start = torch.as_tensor([index == 0], dtype=torch.float32,
                                        device=policy.device)
        with torch.no_grad():
            distribution, states = policy.get_distribution(tensor, states,
                                                            episode_start)
            p_remote = float(distribution.distribution.probs[0, REMOTE].cpu())
        raw_action = REMOTE if p_remote >= .5 else LOCAL
        mode_before = REMOTE if obs[1] else LOCAL
        action = scheduler.choose(p_remote, mode_before)
        area = float(obs[9])
        obs, reward, done, _, info = env.step(action)
        rows.append({
            "frame_key": frame.key,
            "time_s": (frame.time_ms - frames[0].time_ms) / 1000,
            "p_remote": p_remote,
            "person_area_observed": area,
            "mode_before": "REMOTE" if mode_before == REMOTE else "LOCAL",
            "raw_policy_action": "REMOTE" if raw_action == REMOTE else "LOCAL",
            "scheduler_action": "REMOTE" if action == REMOTE else "LOCAL",
            "overridden": int(action != raw_action),
            "reward_received": float(reward),
            "published_index_after_step": info["published_index"],
        })
        if done:
            break
    requests = [event for event in env.core.trace if event[1] == "request"]
    remote_requests = sum(event[3] == REMOTE for event in requests)
    total_reward = sum(row["reward_received"] for row in rows)
    # The forced first LOCAL result is unscored; this is the scored quality
    # component, reconstructed after adding back the remote request price.
    quality_sum = total_reward + price * remote_requests
    return {
        "steps": len(rows),
        "reward": total_reward,
        "quality_sum": quality_sum,
        "remote_requests": remote_requests,
        "remote_share": remote_requests / len(rows),
        "route_changes": sum(a["scheduler_action"] != b["scheduler_action"]
                             for a, b in zip(rows, rows[1:])),
        "overridden_decisions": sum(row["overridden"] for row in rows),
        "first_route": rows[0]["scheduler_action"],
        "last_route": rows[-1]["scheduler_action"],
    }, rows


def plot(rows, title, destination):
    times = [row["time_s"] for row in rows]
    fig, (top, middle, bottom) = plt.subplots(3, 1, figsize=(10, 6),
                                             sharex=True, constrained_layout=True)
    top.plot(times, [row["p_remote"] for row in rows], color="#2563a6")
    top.axhline(.5, color="black", linestyle="--", linewidth=.8)
    top.set(ylabel="P(REMOTE)", ylim=(-.03, 1.03))
    middle.step(times, [int(row["scheduler_action"] == "REMOTE") for row in rows],
                where="post", color="#2563a6")
    middle.scatter([row["time_s"] for row in rows if row["overridden"]],
                   [.5 for row in rows if row["overridden"]], marker="x",
                   color="#c2410c", s=20, label="hysteresis override")
    middle.set(yticks=(0, 1), yticklabels=("LOCAL", "REMOTE"),
               ylim=(-.2, 1.2), ylabel="Route")
    middle.legend(loc="upper right", fontsize=8)
    bottom.plot(times, [row["person_area_observed"] for row in rows],
                color="#b04e20")
    bottom.set(xlabel="Video time [s]", ylabel="Observed person area")
    for axis in (top, middle, bottom):
        axis.grid(alpha=.2)
    fig.suptitle(title)
    fig.savefig(destination, dpi=170)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint_root", type=Path,
                        help="Frozen 22-feature, no-dwell multiseed run")
    args = parser.parse_args()
    root = args.checkpoint_root.resolve()
    protocol = json.loads((root / "protocol.json").read_text(encoding="utf-8"))
    if protocol.get("min_dwell_ms", 0) != 0 or protocol.get("observation_dimensions", 22) != 22:
        parser.error("Expected the original 22-feature / no-dwell checkpoint")
    price = float(protocol["price"])
    train, validation, local_profile, remote_profile = load_data()
    output = Path(__file__).resolve().parent / "runs" / (
        "hysteresis_" + datetime.now().strftime("%Y%m%d_%H%M%S"))
    output.mkdir(parents=True, exist_ok=False)
    (output / "protocol.json").write_text(json.dumps({
        "source_checkpoint_root": str(root), "margins": MARGINS,
        "seeds": SEEDS, "validation_latency_seeds": EVAL_SEEDS,
        "price": price, "test_videos_used": [],
        "method": "Frozen policy; scheduler action is fed back into the 22-feature replay",
    }, indent=2), encoding="utf-8")
    records = []
    for seed in SEEDS:
        folder = root / f"train_seed_{seed}"
        normalizer = VecNormalize.load(
            str(folder / "vecnormalize.pkl"),
            DummyVecEnv([lambda: EpisodePoolEnv(train, local_profile,
                                                remote_profile, price, seed)]))
        normalizer.training = False
        normalizer.norm_reward = False
        model = RecurrentPPO.load(str(folder / "recurrent_ppo.zip"), device="cpu")
        model.policy.set_training_mode(False)
        for split, videos in (("train", train), ("validation", validation)):
            for video in videos:
                eval_seeds = EVAL_SEEDS if split == "validation" else (101,)
                for eval_seed in eval_seeds:
                    for margin in MARGINS:
                        summary, rows = replay(model, normalizer, video.frames,
                                               local_profile, remote_profile,
                                               price, eval_seed, margin)
                        records.append({"split": split, "seed": seed,
                                        "video": video.video_id,
                                        "eval_seed": eval_seed, "margin": margin,
                                        **summary})
                        if split == "validation" and eval_seed == EVAL_SEEDS[0]:
                            stem = f"seed{seed}_{video.video_id}_h{margin:.2f}"
                            with (output / f"{stem}.csv").open(
                                    "w", newline="", encoding="utf-8") as handle:
                                writer = csv.DictWriter(handle, fieldnames=rows[0].keys())
                                writer.writeheader()
                                writer.writerows(rows)
                            plot(rows, stem, output / f"{stem}.png")
        print("SEED_DONE", seed, flush=True)
    with (output / "results.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=records[0].keys())
        writer.writeheader()
        writer.writerows(records)
    print("OUTPUT", output, flush=True)


if __name__ == "__main__":
    main()
