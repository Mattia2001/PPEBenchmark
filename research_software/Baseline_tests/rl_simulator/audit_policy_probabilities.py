"""Read-only checkpoint replay: causal action probabilities and retrospective GT.

No fit is performed. Only the fixed train/validation split from multiseed_real
is loaded; test videos remain sealed. Output is written beside each run under
probability_audit/, never into the original training artifacts.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from sb3_contrib import RecurrentPPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from multiseed_real import load_data
from pilot_training import EpisodePoolEnv
from quality_env import LOCAL, REMOTE, QualityRoutingEnv, quality


VIDEOS = (
    "morning_B_allPPE_outbound", "morning_B_allPPE_return",
    "afternoon_A_allPPE_outbound", "afternoon_A_allPPE_return",
)


def replay(model, normalizer, frames, local_profile, remote_profile, price,
           dwell_ms, dwell_feature, eval_seed):
    env = QualityRoutingEnv(frames, local_profile, remote_profile, price,
                            eval_seed, min_dwell_ms=dwell_ms,
                            dwell_feature=dwell_feature)
    obs, _ = env.reset(seed=eval_seed)
    policy = model.policy
    states = tuple(torch.zeros(policy.lstm_hidden_state_shape, device=policy.device)
                   for _ in range(2))
    rows = []
    for index, frame in enumerate(frames[1:]):
        # Normalize with the frozen train statistics. The policy never receives
        # the current frame's detection, quality, or ground truth.
        normalized = normalizer.normalize_obs(obs[None, :])[0]
        tensor = torch.as_tensor(normalized[None, :], dtype=torch.float32,
                                 device=policy.device)
        episode_start = torch.as_tensor([index == 0], dtype=torch.float32,
                                        device=policy.device)
        with torch.no_grad():
            distribution, states = policy.get_distribution(tensor, states,
                                                            episode_start)
            p_remote = float(distribution.distribution.probs[0, REMOTE].cpu())
        action = REMOTE if p_remote >= .5 else LOCAL
        local_q = quality(frame.truth, frame.local)
        remote_q = quality(frame.truth, frame.remote)
        row = {
            "frame_key": frame.key,
            "time_s": (frame.time_ms - frames[0].time_ms) / 1000,
            "p_remote": p_remote,
            "requested": "REMOTE" if action == REMOTE else "LOCAL",
            "obs_mode": "REMOTE" if obs[1] else "LOCAL",
            "obs_pending": int(obs[2]),
            "obs_source_remote": int(obs[7]),
            "obs_source_age_s": float(obs[5]),
            "obs_person_area": float(obs[9]),
            "obs_gloves_count": float(obs[18]),
            "obs_gloves_confidence": float(obs[19]),
            "obs_dwell_remaining_s": float(obs[22]) if len(obs) == 23 else 0.0,
            "gt_local_quality": local_q,
            "gt_remote_quality": remote_q,
            "gt_net_remote_advantage": remote_q - local_q - price,
        }
        for col, value in enumerate(obs):
            row[f"raw_obs_{col:02d}"] = float(value)
        for col, value in enumerate(normalized):
            row[f"norm_obs_{col:02d}"] = float(value)
        obs, reward, done, _, info = env.step(action)
        row.update({
            "effective": "REMOTE" if info["effective_action"] == REMOTE else "LOCAL",
            "dwell_blocked": int(info["dwell_blocked"]),
            "reward_received": float(reward),
        })
        rows.append(row)
        if done:
            break
    return rows


def plot(rows, title, destination):
    times = [r["time_s"] for r in rows]
    fig, axes = plt.subplots(4, 1, figsize=(11, 8), sharex=True,
                             constrained_layout=True)
    axes[0].plot(times, [r["p_remote"] for r in rows], color="#2563a6")
    axes[0].axhline(.5, color="black", linestyle="--", linewidth=.8)
    axes[0].set(ylabel="P(REMOTE)", ylim=(-.03, 1.03))
    axes[1].step(times, [int(r["effective"] == "REMOTE") for r in rows],
                 where="post", color="#2563a6", label="effective")
    axes[1].scatter([r["time_s"] for r in rows if r["dwell_blocked"]],
                    [.5 for r in rows if r["dwell_blocked"]],
                    marker="x", color="#c2410c", s=22, label="blocked request")
    axes[1].set(yticks=[0, 1], yticklabels=["LOCAL", "REMOTE"],
                ylim=(-.2, 1.2), ylabel="Route")
    axes[1].legend(loc="upper right", fontsize=8)
    axes[2].plot(times, [r["obs_person_area"] for r in rows], color="#b04e20",
                 label="person area")
    axes[2].plot(times, [r["obs_gloves_confidence"] for r in rows],
                 color="#7c3aed", alpha=.55, label="gloves confidence")
    axes[2].set_ylabel("Observed features")
    axes[2].legend(loc="upper right", fontsize=8)
    axes[3].plot(times, [r["gt_net_remote_advantage"] for r in rows],
                 color="#16803c")
    axes[3].axhline(0, color="black", linewidth=.8)
    axes[3].set(xlabel="Video time [s]", ylabel="Qremote - Qlocal - price")
    for axis in axes:
        axis.grid(alpha=.2)
    fig.suptitle(title + "  |  GT advantage is retrospective, not a policy input")
    fig.savefig(destination, dpi=170)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("run_root", type=Path)
    parser.add_argument("--seeds", type=int, nargs="+", default=(10, 20, 50))
    parser.add_argument("--eval-seed", type=int, default=101)
    args = parser.parse_args()
    root = args.run_root.resolve()
    protocol = json.loads((root / "protocol.json").read_text(encoding="utf-8"))
    price = float(protocol["price"])
    dwell_ms = int(protocol.get("min_dwell_ms", 0))
    dwell_feature = protocol.get("observation_dwell_feature")
    train, validation, local_profile, remote_profile = load_data()
    selected = [video for video in (*train, *validation) if video.video_id in VIDEOS]
    output = root / "probability_audit"
    output.mkdir(exist_ok=True)
    summary = []
    for seed in args.seeds:
        folder = root / f"train_seed_{seed}"
        normalizer = VecNormalize.load(
            str(folder / "vecnormalize.pkl"),
            DummyVecEnv([lambda: EpisodePoolEnv(train, local_profile, remote_profile,
                                                price, seed, min_dwell_ms=dwell_ms,
                                                dwell_feature=dwell_feature)]))
        normalizer.training = False
        normalizer.norm_reward = False
        model = RecurrentPPO.load(str(folder / "recurrent_ppo"), device="cpu")
        model.policy.set_training_mode(False)
        for video in selected:
            rows = replay(model, normalizer, video.frames, local_profile,
                          remote_profile, price, dwell_ms, dwell_feature,
                          args.eval_seed)
            stem = f"seed{seed}_{video.video_id}"
            with (output / f"{stem}.csv").open("w", newline="", encoding="utf-8") as handle:
                writer = csv.DictWriter(handle, fieldnames=rows[0].keys())
                writer.writeheader()
                writer.writerows(rows)
            plot(rows, stem, output / f"{stem}.png")
            thirds = np.array_split(np.asarray([r["p_remote"] for r in rows]), 3)
            record = {
                "seed": seed, "video": video.video_id, "n": len(rows),
                "p_remote_thirds": [round(float(x.mean()), 4) for x in thirds],
                "switches": sum(a["effective"] != b["effective"]
                                for a, b in zip(rows, rows[1:])),
                "blocked": sum(r["dwell_blocked"] for r in rows),
                "first": rows[0]["effective"], "last": rows[-1]["effective"],
            }
            summary.append(record)
            print(record, flush=True)
    (output / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("OUTPUT", output, flush=True)


if __name__ == "__main__":
    main()
