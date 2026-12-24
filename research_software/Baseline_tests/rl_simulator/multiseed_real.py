"""Five-seed robustness check for the frozen normalized RecurrentPPO pilot.

Uses only the seven train and two validation videos. The sealed test videos are
never loaded. Run in the PPE RL WSL environment from any working directory.
"""

from __future__ import annotations

import argparse
import csv
import json
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import matplotlib.pyplot as plt
from sb3_contrib import RecurrentPPO
from stable_baselines3.common.logger import configure
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from pilot_training import EpisodePoolEnv, ReplaySpec, rollout
from quality_env import LOCAL, REMOTE, load_frames, load_profile


PRICE = 0.07
TRAIN_SEEDS = (10, 20, 30, 40, 50)
EVAL_SEEDS = (101, 102, 103)
TIMESTEPS = 32768


def load_data():
    base = Path(__file__).resolve().parent.parent
    b = base / "Video_ground_truth" / "quality_frames_v1"
    a = base / "Video_ground_truth" / "quality_frames_A_v1"
    e = base / "Video_ground_truth" / "quality_frames_expanded_v1"
    e_local = "runs/local_yolo26n640_fp32_npu/predictions.jsonl"
    e_remote = "runs/remote_yolo26n960_720p_jpeg80/predictions.jsonl"

    def spec(root, name, local, remote):
        return ReplaySpec(name, tuple(load_frames(root, name, local, remote)))

    train = (
        spec(b, "morning_B_allPPE_outbound", "local_npu_1794304856129.jsonl",
             "remote_yolo26n960.jsonl"),
        spec(a, "morning_A_noVest", "local_npu_1794389633254.jsonl",
             "remote_yolo26n960_A_v1.jsonl"),
        *(spec(e, name, e_local, e_remote) for name in (
            "morning_B_allPPE_return", "morning_A_noGloves",
            "morning_B_noHelmet", "morning_B_allPPE_occlusion",
            "afternoon_A_allPPE_artificial")),
    )
    validation = (
        spec(a, "afternoon_A_allPPE_outbound", "local_npu_1794389633254.jsonl",
             "remote_yolo26n960_A_v1.jsonl"),
        spec(e, "afternoon_A_allPPE_return", e_local, e_remote),
    )
    assert {x.video_id for x in train}.isdisjoint({x.video_id for x in validation})
    assert [len(x.frames) for x in train] == [87, 84, 71, 50, 81, 90, 51]
    assert [len(x.frames) for x in validation] == [54, 61]

    def one_archive(folder):
        choices = sorted(folder.glob("*_analysis.zip"))
        if len(choices) != 1:
            raise ValueError(f"Expected one analysis ZIP in {folder}: {choices}")
        return choices[0]

    local_zip = one_archive(base / "L — local matrix (before remote)" / "YOLO26n_640_fp32_NPU")
    remote_zip = one_archive(base / "Remote segment" / "WiFi" / "YOLO26n_960_720p_JPEG80")
    local_profile = load_profile(local_zip, "LOCAL", "NPU")
    remote_profile = load_profile(remote_zip, "REMOTE")
    return train, validation, local_profile, remote_profile


def transition_list(rows):
    return [{"frame": current["frame_key"], "source_time_ms": current["source_time_ms"],
             "from": previous["effective"], "to": current["effective"],
             "person_area_observed": current["person_area_observed"]}
            for previous, current in zip(rows, rows[1:])
            if previous["effective"] != current["effective"]]


def plot_route_area(rows, title, destination):
    """The first evaluation-latency seed is the fixed visual representative."""
    time_s = np.asarray([float(row["source_time_ms"]) / 1000 for row in rows])
    route = np.asarray([int(row["effective"] == "REMOTE") for row in rows])
    area = np.asarray([float(row["person_area_observed"]) for row in rows])
    fig, (top, bottom) = plt.subplots(2, 1, figsize=(10, 5), sharex=True,
                                      gridspec_kw={"height_ratios": [1, 2]},
                                      constrained_layout=True)
    top.step(time_s, route, where="post", color="#2563a6", linewidth=1.8)
    top.set_yticks([0, 1], ["LOCAL", "REMOTE"])
    top.set_ylim(-0.2, 1.2)
    top.set_ylabel("Route scelta")
    bottom.plot(time_s, area, color="#b04e20", linewidth=1.7)
    bottom.set_ylabel("Area persona / frame")
    bottom.set_xlabel("Tempo video [s]")
    for index in range(1, len(rows)):
        if route[index] != route[index - 1]:
            bottom.axvline(time_s[index], color="#555555", alpha=.18, linewidth=.8)
    top.grid(axis="x", alpha=.2)
    bottom.grid(alpha=.2)
    fig.suptitle(title)
    fig.savefig(destination, dpi=170)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, nargs="+", default=TRAIN_SEEDS)
    parser.add_argument("--price", type=float, default=PRICE)
    parser.add_argument("--dwell-ms", type=int, default=2000)
    parser.add_argument("--dwell-feature", choices=("auto", "on", "off"),
                        default="auto",
                        help="Independently include the dwell-remaining observation")
    args = parser.parse_args()
    if len(set(args.seeds)) != len(args.seeds):
        parser.error("Duplicate training seed")
    if args.dwell_ms < 0:
        parser.error("--dwell-ms must be nonnegative")
    if not np.isfinite(args.price) or args.price < 0:
        parser.error("--price must be finite and nonnegative")
    dwell_feature = (bool(args.dwell_ms) if args.dwell_feature == "auto" else
                     args.dwell_feature == "on")
    torch.set_num_threads(1)
    train, validation, local_profile, remote_profile = load_data()
    price_tag = format(args.price, ".6g").replace(".", "p")
    condition = f"{23 if dwell_feature else 22}features_{args.dwell_ms}ms_price{price_tag}"
    root = Path(__file__).resolve().parent / "runs" / ("multiseed_" + condition + "_" + datetime.now().strftime("%Y%m%d_%H%M%S"))
    root.mkdir(parents=True, exist_ok=False)
    (root / "protocol.json").write_text(json.dumps({
        "train_seeds": args.seeds, "eval_seeds": EVAL_SEEDS, "price": args.price,
        "min_dwell_ms": args.dwell_ms,
        "observation_dwell_feature": dwell_feature,
        "observation_dimensions": 23 if dwell_feature else 22,
        "timesteps": TIMESTEPS, "train_videos": [x.video_id for x in train],
        "validation_videos": [x.video_id for x in validation], "test_videos_used": [],
        "normalization": "train-only observations and rewards; frozen observations and raw reward in validation",
        "architecture": "MlpLstmPolicy, LSTM32, pi/vf[32]",
        "hyperparameters": {"n_steps": 128, "batch_size": 128, "n_epochs": 5,
                            "learning_rate": 0.0003, "gamma": 0.99, "ent_coef": 0.01},
    }, indent=2), encoding="utf-8")
    print("RUN_ROOT", root, flush=True)
    results = []

    for seed in args.seeds:
        folder = root / f"train_seed_{seed}"
        folder.mkdir()
        env = VecNormalize(
            DummyVecEnv([lambda seed=seed: EpisodePoolEnv(
                train, local_profile, remote_profile, args.price, seed,
                min_dwell_ms=args.dwell_ms, dwell_feature=dwell_feature)]),
            norm_obs=True, norm_reward=True, gamma=0.99)
        model = RecurrentPPO(
            "MlpLstmPolicy", env, device="cpu", seed=seed, verbose=0,
            n_steps=128, batch_size=128, n_epochs=5, learning_rate=3e-4,
            gamma=0.99, ent_coef=0.01,
            policy_kwargs={"lstm_hidden_size": 32, "net_arch": {"pi": [32], "vf": [32]}},
        )
        model.set_logger(configure(str(folder), ["csv"]))
        model.learn(total_timesteps=TIMESTEPS, log_interval=8, progress_bar=False)
        model.save(str(folder / "recurrent_ppo"))
        env.save(str(folder / "vecnormalize.pkl"))
        env.training = False
        env.norm_reward = False

        def agent(obs, state, episode_start):
            normalized = env.normalize_obs(np.asarray(obs, dtype=np.float32)[None, :])[0]
            action, next_state = model.predict(
                normalized, state=state,
                episode_start=np.array([episode_start], dtype=bool), deterministic=True)
            return int(np.asarray(action).item()), next_state

        for video in validation:
            for eval_seed in EVAL_SEEDS:
                for controller, choose in (("always_local", lambda obs, state, start: (LOCAL, state)),
                                           ("always_remote", lambda obs, state, start: (REMOTE, state)),
                                           ("recurrent_ppo", agent)):
                    summary, rows = rollout(video.frames, local_profile, remote_profile,
                                            args.price, eval_seed, choose,
                                            min_dwell_ms=args.dwell_ms,
                                            dwell_feature=dwell_feature)
                    record = {"train_seed": seed, "video": video.video_id,
                              "eval_seed": eval_seed, "controller": controller,
                              **summary, "remote_share": summary["remote_requests"] / summary["steps"],
                              "raw_quality_sum": summary["reward"] + args.price * summary["remote_requests"],
                              "transitions": json.dumps(transition_list(rows))}
                    results.append(record)
                    if controller == "recurrent_ppo":
                        with (folder / f"{video.video_id}_eval{eval_seed}_timeline.csv").open(
                                "w", newline="", encoding="utf-8") as handle:
                            writer = csv.DictWriter(handle, fieldnames=rows[0].keys())
                            writer.writeheader()
                            writer.writerows(rows)
                        if eval_seed == EVAL_SEEDS[0]:
                            plot_route_area(rows, f"Train seed {seed} · {video.video_id}",
                                            folder / f"{video.video_id}_route_area.png")
            mine = [r for r in results if r["train_seed"] == seed and
                    r["video"] == video.video_id and r["controller"] == "recurrent_ppo"]
            print("SEED", seed, video.video_id, "reward", round(np.mean([r["reward"] for r in mine]), 3),
                  "remote", round(np.mean([r["remote_requests"] for r in mine]), 2),
                  "blocked", round(np.mean([r["blocked_switches"] for r in mine]), 2),
                  "transitions", mine[0]["transitions"], flush=True)
        with (root / "results.csv").open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=results[0].keys())
            writer.writeheader()
            writer.writerows(results)
    print("COMPLETE", root, flush=True)


if __name__ == "__main__":
    main()
