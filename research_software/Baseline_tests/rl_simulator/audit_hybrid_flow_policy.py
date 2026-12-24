"""Frozen-checkpoint P(REMOTE) audit on the local-first on-policy trajectory.

The baseline trajectory remains LOCAL at every decision. If the policy asks
for REMOTE anywhere, subsequent shadow observations are not on-policy and a
full optical-flow replay is required for that episode. Ground-truth gains are
joined retrospectively from the existing static-route audit, never fed to PPO.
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
import torch
from sb3_contrib import RecurrentPPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from hybrid_quality_env import HybridQualityEnv, HybridReplayCore
from hybrid_flow_env import HybridFlowReplayCore
from evaluate_sparse_flow_hybrid30 import image_paths
from flow_training_utils import EpisodeGrayCache
from quality_env import LOCAL, REMOTE
from train_hybrid_30fps import (EVAL_SEEDS, TRAIN_NAMES, TRAIN_ROOT,
                                 VALIDATION_ROOTS, VAL_NAMES, episodes,
                                 load_data)


RUN = Path(__file__).resolve().parent / "runs" / "hybrid30_flow_seed10_20261119_121047"
AUDIT = Path(__file__).resolve().parent / "runs" / "hybrid30_seed10_20261119_085701"


def static_gain(split):
    path = AUDIT / f"incremental_flow_env_{split}_ticks.csv"
    paired = defaultdict(dict)
    for row in csv.DictReader(path.open(encoding="utf-8", newline="")):
        if row["mode"] in ("local", "remote_flow_device_cost"):
            paired[(row["episode"], int(row["seed"]), row["evaluation_key"])][row["mode"]] = float(row["net_reward"])
    if any(set(item) != {"local", "remote_flow_device_cost"} for item in paired.values()):
        raise ValueError(f"Incomplete static-route pairs: {path}")
    return {key: value["remote_flow_device_cost"]-value["local"]
            for key, value in paired.items()}


def probability(policy, normalizer, obs, states, first):
    normalized = normalizer.normalize_obs(np.asarray(obs, dtype=np.float32)[None, :])
    tensor = torch.as_tensor(normalized, dtype=torch.float32, device=policy.device)
    start = torch.as_tensor([first], dtype=torch.float32, device=policy.device)
    with torch.no_grad():
        distribution, next_states = policy.get_distribution(tensor, states, start)
        p_remote = float(distribution.distribution.probs[0, REMOTE].cpu())
    return p_remote, next_states, normalized[0]


def replay(ep, profiles, price, seed, policy, normalizer, gain,
           image_provider=None):
    if image_provider is None:
        core = HybridReplayCore(ep.pts_ms, ep.available, ep.decision_indices,
                                *profiles, price, seed)
    else:
        core = HybridFlowReplayCore(ep.pts_ms, ep.available,
                                    ep.decision_indices, *profiles,
                                    image_provider, price, seed)
    obs, _ = core.reset(seed)
    states = tuple(torch.zeros(policy.lstm_hidden_state_shape, device=policy.device)
                   for _ in range(2))
    rows = []
    first = True
    while True:
        p_remote, states, normalized = probability(policy, normalizer, obs,
                                                    states, first)
        would_remote = p_remote >= .5
        before = obs
        action = REMOTE if image_provider is not None and would_remote else LOCAL
        obs, _, done, info = core.step(action)
        key = (ep.video_id, seed, info["evaluation_frame_key"])
        row = {"split": "train" if ep.video_id in TRAIN_IDS else "validation",
               "episode": ep.video_id, "latency_seed": seed,
               "decision_key": info["decision_frame_key"],
               "evaluation_key": info["evaluation_frame_key"],
               "time_s": (ep.available[core.decisions[core.position-1]].time_ms-
                          ep.pts_ms[0])/1000,
               "p_remote": p_remote, "would_choose_remote": int(would_remote),
               "executed_action": "REMOTE" if action == REMOTE else "LOCAL",
               "on_policy": int(image_provider is not None or not would_remote),
               "obs_person_area": float(before[9]),
               "obs_gloves_confidence": float(before[19]),
               "obs_source_age_s": float(before[5]),
               "obs_source_remote": int(before[7]),
               "static_route_net_gain": gain[key],
               "gain_positive": int(gain[key] > 0)}
        for i, value in enumerate(before):
            row[f"raw_obs_{i:02d}"] = float(value)
        for i, value in enumerate(normalized):
            row[f"norm_obs_{i:02d}"] = float(value)
        rows.append(row)
        first = False
        if done:
            break
    return rows


def plot(rows, destination):
    time = [r["time_s"] for r in rows]
    fig, axes = plt.subplots(3, 1, sharex=True, figsize=(10, 7),
                             constrained_layout=True)
    axes[0].plot(time, [r["p_remote"] for r in rows], "o-", color="#1d4ed8")
    axes[0].axhline(.5, color="black", linestyle="--", linewidth=.8)
    axes[0].set(ylabel="P(REMOTE)", ylim=(0, 1))
    axes[1].plot(time, [r["obs_person_area"] for r in rows], "o-", color="#c2410c")
    axes[1].set_ylabel("Observed person area")
    axes[2].plot(time, [r["static_route_net_gain"] for r in rows], "o-",
                 color="#15803d")
    axes[2].axhline(0, color="black", linewidth=.8)
    axes[2].set(xlabel="Time within annotated window [s]",
                ylabel="REMOTE+LK − LOCAL\n(static-route net reward)")
    for axis in axes:
        axis.grid(alpha=.25)
    fig.suptitle(rows[0]["episode"] + " | latency seed " + str(rows[0]["latency_seed"]) +
                 " | GT gain is retrospective, not a policy input")
    fig.savefig(destination, dpi=150)
    plt.close(fig)


def main():
    torch.set_num_threads(1)
    protocol = json.loads((RUN / "protocol.json").read_text(encoding="utf-8"))
    price = float(protocol["price_per_remote_interval"])
    train = episodes((TRAIN_ROOT,), TRAIN_NAMES, "train")
    validation = episodes(VALIDATION_ROOTS, VAL_NAMES, "val")
    global TRAIN_IDS
    TRAIN_IDS = {ep.video_id for ep in train}
    _, _, local, remote = load_data()
    profiles = local, remote
    first = train[0]
    dummy = DummyVecEnv([lambda: HybridQualityEnv(first.pts_ms, first.available,
                                                  first.decision_indices, *profiles,
                                                  price=price, seed=10)])
    normalizer = VecNormalize.load(str(RUN / "vecnormalize.pkl"), dummy)
    normalizer.training = False
    normalizer.norm_reward = False
    model = RecurrentPPO.load(str(RUN / "recurrent_ppo"), device="cpu")
    model.policy.set_training_mode(False)
    destination = RUN / "probability_audit"
    destination.mkdir(exist_ok=True)
    records, summary = [], []
    train_images = EpisodeGrayCache(image_paths((TRAIN_ROOT,)))
    for split, pool in (("train", train), ("validation", validation)):
        gain = static_gain(split)
        for ep in pool:
            for seed in EVAL_SEEDS:
                rows = replay(ep, profiles, price, seed, model.policy,
                              normalizer, gain)
                if any(row["would_choose_remote"] for row in rows):
                    if split != "train":
                        raise AssertionError("Validation expected all-local from saved evaluation")
                    rows = replay(ep, profiles, price, seed, model.policy,
                                  normalizer, gain, train_images.provider(ep))
                records.extend(rows)
                p = np.asarray([r["p_remote"] for r in rows])
                net = np.asarray([r["static_route_net_gain"] for r in rows])
                item = {"split": split, "episode": ep.video_id, "latency_seed": seed,
                        "decisions": len(rows), "p_remote_min": float(p.min()),
                        "p_remote_median": float(np.median(p)),
                        "p_remote_max": float(p.max()),
                        "p_remote_mean": float(p.mean()),
                        "would_remote": int((p >= .5).sum()),
                        "static_gain_positive": int((net > 0).sum()),
                        "static_gain_mean": float(net.mean())}
                summary.append(item)
                if seed == EVAL_SEEDS[0]:
                    plot(rows, destination / f"{ep.video_id}_seed{seed}.png")
                print(split, ep.video_id, seed, "p_med", round(item["p_remote_median"], 4),
                      "p_max", round(item["p_remote_max"], 4),
                      "would_remote", item["would_remote"], "/", len(rows), flush=True)
    for name, rows in (("decisions.csv", records), ("summary.csv", summary)):
        with (destination / name).open("w", encoding="utf-8", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)
    print("ON_POLICY: affected train episodes replayed with full LK;"
          " all-local shadow exact elsewhere", flush=True)
    print("OUTPUT", destination, flush=True)


if __name__ == "__main__":
    main()
