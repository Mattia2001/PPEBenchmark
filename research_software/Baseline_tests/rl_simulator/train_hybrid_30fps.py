"""Pilot RecurrentPPO on dense train windows with sparse, causal GT rewards.

Each contiguous source-frame range is an independent episode. Camera ticks use
the measured source PTS (~30 FPS); decisions/rewards occur only at annotated
frames (~1 Hz). Validation windows are never included in the fit.
"""

from __future__ import annotations

import argparse
import csv
import json
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
from sb3_contrib import RecurrentPPO
from stable_baselines3.common.logger import configure
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from hybrid_quality_env import HybridEpisode, HybridEpisodePoolEnv, HybridQualityEnv
from multiseed_real import load_data
from quality_env import LOCAL, REMOTE, load_frames


HERE = Path(__file__).resolve().parent
DATA = HERE.parent / "Video_ground_truth"
LOCAL_FILE = "runs/local_yolo26n640_fp32_npu/predictions.jsonl"
REMOTE_FILE = "runs/remote_yolo26n960_720p_jpeg80/predictions.jsonl"
TRAIN_ROOT = DATA / "quality_train_dense_v1"
VALIDATION_ROOTS = (DATA / "quality_transition_windows_v1",
                    DATA / "quality_transition_return_extension_v1")
TRAIN_NAMES = ("morning_B_allPPE_outbound", "morning_B_allPPE_return", "morning_A_noVest")
VAL_NAMES = ("afternoon_A_allPPE_outbound", "afternoon_A_allPPE_return")
EVAL_SEEDS = (101, 102, 103)


def episodes(roots, names, split):
    """Join aligned replay records, then split at real source-frame gaps."""
    rows_by_key, frames_by_key = {}, {}
    for root in roots:
        manifest = json.loads((root / "run_manifest.json").read_text(encoding="utf-8"))
        if manifest["split"] != split or (split != "test" and manifest.get("test_videos_used")):
            raise ValueError(f"Unexpected split/test use in {root}")
        rows = list(csv.DictReader((root / "frames.csv").open(encoding="utf-8", newline="")))
        if split == "test" and set(manifest.get("test_videos_used", [])) != {
                row["video_id"] for row in rows}:
            raise ValueError(f"Test manifest IDs disagree with frame table: {root}")
        for row in rows:
            if row["video_id"] in names:
                if row["frame_key"] in rows_by_key:
                    raise ValueError(f"Duplicate frame: {row['frame_key']}")
                rows_by_key[row["frame_key"]] = row
        for name in names:
            if any(row["video_id"] == name for row in rows):
                for frame in load_frames(root, name, LOCAL_FILE, REMOTE_FILE):
                    frames_by_key[frame.key] = frame
    if set(rows_by_key) != set(frames_by_key):
        raise ValueError("Frame CSV and paired predictions disagree")
    result = []
    for name in names:
        selected = sorted((row for row in rows_by_key.values() if row["video_id"] == name),
                          key=lambda row: int(row["source_frame_index"]))
        if not selected:
            raise ValueError(f"No frames for {name}")
        chunks = []
        for row in selected:
            if not chunks or int(row["source_frame_index"]) != int(chunks[-1][-1]["source_frame_index"]) + 1:
                chunks.append([])
            chunks[-1].append(row)
        for chunk in chunks:
            annotated = [i for i, row in enumerate(chunk) if row["annotated"].lower() == "true"]
            if len(annotated) < 3 or annotated[0] != 0 or annotated[-1] != len(chunk) - 1:
                raise ValueError(f"Incomplete annotated endpoints: {name} {chunk[0]['source_frame_index']}")
            frames = [frames_by_key[row["frame_key"]] for row in chunk]
            if any(frames[i].truth for i in range(len(frames)) if i not in annotated):
                raise ValueError("Unannotated frame has GT")
            if any(b.time_ms <= a.time_ms for a, b in zip(frames, frames[1:])):
                raise ValueError("Non-increasing PTS")
            first, last = chunk[0]["source_frame_index"], chunk[-1]["source_frame_index"]
            result.append(HybridEpisode(f"{name}_{first}_{last}",
                                        tuple(f.time_ms for f in frames),
                                        dict(enumerate(frames)), tuple(annotated)))
    return tuple(result)


def evaluate(episode, profiles, price, seed, controller, normalize_obs=None, model=None):
    env = HybridQualityEnv(episode.pts_ms, episode.available,
                           episode.decision_indices, *profiles, price=price, seed=seed)
    obs, _ = env.reset(seed=seed)
    state, start = None, True
    rows = []
    while True:
        if controller == "always_local":
            action = LOCAL
        elif controller == "always_remote":
            action = REMOTE
        else:
            normalized = normalize_obs(obs[None, :])[0]
            predicted, state = model.predict(normalized, state=state,
                                             episode_start=np.array([start], dtype=bool),
                                             deterministic=True)
            action = int(np.asarray(predicted).item())
        before = obs.copy()
        obs, reward, done, truncated, info = env.step(action)
        rows.append({"episode": episode.video_id, "eval_seed": seed,
                     "controller": controller, "decision_key": info["decision_frame_key"],
                     "evaluation_key": info["evaluation_frame_key"],
                     "action": "REMOTE" if action == REMOTE else "LOCAL",
                     "observed_person_area": float(before[9]),
                     "visible_source_key": info["visible_source_key"],
                     "visible_source_route": info["visible_source_route"],
                     "visible_source_age_ms": info["visible_source_age_ms"],
                     "visible_macro_f1": info["visible_macro_f1"],
                     "remote_interval_price": info["remote_interval_price"],
                     "reward": reward,
                     "admitted_local": info["admitted_local_in_interval"],
                     "admitted_remote": info["admitted_remote_in_interval"]})
        start = False
        if done or truncated:
            break
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=10)
    parser.add_argument("--price", type=float, default=.07)
    parser.add_argument("--timesteps", type=int, default=32768)
    args = parser.parse_args()
    if not np.isfinite(args.price) or args.price < 0 or args.timesteps <= 0:
        parser.error("Price must be finite/nonnegative and timesteps positive")
    torch.set_num_threads(1)
    train = episodes((TRAIN_ROOT,), TRAIN_NAMES, "train")
    validation = episodes(VALIDATION_ROOTS, VAL_NAMES, "val")
    if len(train) != 5 or len(validation) != 3:
        raise ValueError(f"Unexpected train/validation windows: {len(train)}/{len(validation)}")
    if sum(len(ep.available) for ep in train) != 2135:
        raise ValueError("Dense train replay incomplete")
    if {ep.video_id.split("_")[0] for ep in train} & {"afternoon"}:
        raise ValueError("Validation leakage")
    _, _, local_profile, remote_profile = load_data()
    profiles = (local_profile, remote_profile)
    root = HERE / "runs" / ("hybrid30_seed" + str(args.seed) + "_" +
                             datetime.now().strftime("%Y%m%d_%H%M%S"))
    root.mkdir(parents=True, exist_ok=False)
    protocol = {"train_episodes": [{"id": ep.video_id, "camera_frames": len(ep.pts_ms),
                                     "annotated_decisions": len(ep.decision_indices)} for ep in train],
                "validation_episodes": [ep.video_id for ep in validation],
                "test_videos_used": [], "seed": args.seed, "eval_seeds": EVAL_SEEDS,
                "price_per_remote_interval": args.price, "timesteps": args.timesteps,
                "reward": "next annotated frame visible macro-F1@IoU0.5 minus remote interval price",
                "architecture": "RecurrentPPO MlpLstmPolicy LSTM32 pi/vf[32]",
                "normalization": "train-only obs/reward; frozen obs and raw reward for validation"}
    (root / "protocol.json").write_text(json.dumps(protocol, indent=2), encoding="utf-8")
    print("RUN_ROOT", root, flush=True)
    env = VecNormalize(DummyVecEnv([lambda: HybridEpisodePoolEnv(
        train, *profiles, price=args.price, seed=args.seed)]),
        norm_obs=True, norm_reward=True, gamma=.99)
    model = RecurrentPPO("MlpLstmPolicy", env, device="cpu", seed=args.seed, verbose=0,
                         n_steps=128, batch_size=128, n_epochs=5, learning_rate=3e-4,
                         gamma=.99, ent_coef=.01,
                         policy_kwargs={"lstm_hidden_size": 32,
                                        "net_arch": {"pi": [32], "vf": [32]}})
    model.set_logger(configure(str(root), ["csv"]))
    model.learn(total_timesteps=args.timesteps, log_interval=8, progress_bar=False)
    model.save(str(root / "recurrent_ppo"))
    env.save(str(root / "vecnormalize.pkl"))
    env.training = False
    env.norm_reward = False
    all_rows = []
    for ep in validation:
        for seed in EVAL_SEEDS:
            for controller in ("always_local", "always_remote", "recurrent_ppo"):
                rows = evaluate(ep, profiles, args.price, seed, controller,
                                env.normalize_obs, model)
                all_rows.extend(rows)
                print(ep.video_id, seed, controller, "reward", round(sum(r["reward"] for r in rows), 3),
                      "remote_intervals", sum(r["action"] == "REMOTE" for r in rows),
                      "switches", sum(a["action"] != b["action"] for a, b in zip(rows, rows[1:])),
                      flush=True)
    with (root / "validation_timeline.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=all_rows[0].keys())
        writer.writeheader()
        writer.writerows(all_rows)
    print("COMPLETE", root, flush=True)


if __name__ == "__main__":
    main()
