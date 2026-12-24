"""One-step operational-feature ablation with frozen recurrent state.

At each *on-policy* decision, evaluate counterfactual observations using the
same LSTM input state. Advance the real replay only with the unmodified
observation/action. These interventions are sensitivity probes, not valid
alternative trajectories or causal estimates of training effects.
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
from quality_env import LOCAL, REMOTE, QualityRoutingEnv


VIDEOS = (
    "morning_B_allPPE_outbound", "morning_B_allPPE_return",
    "afternoon_A_allPPE_outbound", "afternoon_A_allPPE_return",
)
OPERATIVE_INDICES = {"mode": 1, "pending": 2, "last_action": 3,
                     "source_route": 7}


def probability(policy, normalizer, raw_obs, states, episode_start):
    normalized = normalizer.normalize_obs(np.asarray(raw_obs, dtype=np.float32)[None, :])
    tensor = torch.as_tensor(normalized, dtype=torch.float32, device=policy.device)
    start = torch.as_tensor([episode_start], dtype=torch.float32, device=policy.device)
    # Clones make the fixed-state comparison explicit, including if an
    # implementation ever changes LSTM internals to mutate input tensors.
    with torch.no_grad():
        distribution, next_states = policy.get_distribution(
            tensor, tuple(s.clone() for s in states), start)
        p_remote = float(distribution.distribution.probs[0, REMOTE].cpu())
    return p_remote, next_states


def variants(obs):
    for name, index in OPERATIVE_INDICES.items():
        changed = obs.copy()
        changed[index] = 1.0 - changed[index]
        yield f"flip_{name}", changed
    # This is more internally coherent than flipping mode alone, but the
    # published source may legitimately differ from the current mode.
    changed = obs.copy()
    for index in (1, 3):
        changed[index] = 1.0 - changed[index]
    yield "flip_mode_and_last_action", changed
    if len(obs) == 23:
        for name, value in (("dwell_zero", 0.0), ("dwell_one_second", 1.0)):
            changed = obs.copy()
            changed[22] = value
            yield name, changed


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
        start = index == 0
        baseline, next_states = probability(policy, normalizer, obs, states, start)
        row = {
            "frame_key": frame.key,
            "time_s": (frame.time_ms - frames[0].time_ms) / 1000,
            "p_original": baseline,
            "obs_mode": "REMOTE" if obs[1] else "LOCAL",
            "obs_pending": int(obs[2]),
            "obs_last_action": "REMOTE" if obs[3] else "LOCAL",
            "obs_source_route": "REMOTE" if obs[7] else "LOCAL",
            "obs_person_area": float(obs[9]),
            "obs_gloves_confidence": float(obs[19]),
            "obs_dwell_remaining_s": float(obs[22]) if len(obs) == 23 else 0.0,
        }
        for name, changed in variants(obs):
            p, _ = probability(policy, normalizer, changed, states, start)
            row[f"p_{name}"] = p
            row[f"delta_{name}"] = p - baseline
            row[f"crosses_half_{name}"] = int((p >= .5) != (baseline >= .5))
        action = REMOTE if baseline >= .5 else LOCAL
        obs, _, done, _, info = env.step(action)
        row.update({"requested": "REMOTE" if action == REMOTE else "LOCAL",
                    "effective": "REMOTE" if info["effective_action"] == REMOTE else "LOCAL",
                    "dwell_blocked": int(info["dwell_blocked"])})
        rows.append(row)
        states = next_states
        if done:
            break
    return rows


def summarize(rows, seed, video):
    names = [key.removeprefix("delta_") for key in rows[0] if key.startswith("delta_")]
    result = {"seed": seed, "video": video, "n": len(rows)}
    for name in names:
        deltas = np.asarray([row[f"delta_{name}"] for row in rows])
        result[f"mean_abs_delta_{name}"] = round(float(np.mean(np.abs(deltas))), 5)
        result[f"threshold_crossings_{name}"] = int(sum(
            row[f"crosses_half_{name}"] for row in rows))
        for mode in ("LOCAL", "REMOTE"):
            selected = [row[f"delta_{name}"] for row in rows
                        if row["obs_mode"] == mode]
            result[f"mean_signed_delta_{name}_in_{mode.lower()}"] = (
                round(float(np.mean(selected)), 5) if selected else None)
    return result


def plot(rows, title, destination):
    time = [row["time_s"] for row in rows]
    fig, (upper, middle, lower) = plt.subplots(
        3, 1, figsize=(11, 7), sharex=True, constrained_layout=True)
    for key, label, color in (
        ("p_original", "original", "#2563a6"),
        ("p_flip_mode", "mode flipped", "#c2410c"),
        ("p_flip_last_action", "last action flipped", "#7c3aed"),
        ("p_flip_mode_and_last_action", "mode + last action flipped", "#16803c"),
    ):
        upper.plot(time, [row[key] for row in rows], label=label,
                   color=color, alpha=.85)
    upper.axhline(.5, color="black", linestyle="--", linewidth=.8)
    upper.set(ylabel="P(REMOTE)", ylim=(-.03, 1.03))
    upper.legend(loc="upper right", fontsize=8, ncol=2)
    middle.step(time, [int(row["effective"] == "REMOTE") for row in rows],
                where="post", color="#2563a6")
    middle.set(yticks=(0, 1), yticklabels=("LOCAL", "REMOTE"),
               ylim=(-.2, 1.2), ylabel="Actual route")
    lower.plot(time, [row["obs_person_area"] for row in rows],
               color="#b04e20")
    lower.set(xlabel="Video time [s]", ylabel="Observed person area")
    for axis in (upper, middle, lower):
        axis.grid(alpha=.2)
    fig.suptitle(title + " | one-step, fixed-LSTM-state interventions")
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
    output = root / "operational_ablation"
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
            result = summarize(rows, seed, video.video_id)
            summary.append(result)
            print({key: value for key, value in result.items()
                   if key in ("seed", "video", "n", "mean_abs_delta_flip_mode",
                              "threshold_crossings_flip_mode",
                              "mean_abs_delta_flip_last_action",
                              "threshold_crossings_flip_last_action",
                              "mean_abs_delta_dwell_zero",
                              "threshold_crossings_dwell_zero")}, flush=True)
    (output / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("OUTPUT", output, flush=True)


if __name__ == "__main__":
    main()
