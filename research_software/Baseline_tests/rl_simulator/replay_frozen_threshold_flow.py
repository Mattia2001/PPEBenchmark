"""Train-only causal threshold selection, then frozen validation at 30 FPS + LK.

This is a diagnostic controller for an existing checkpoint, not PPO training.
The recurrent state advances on the actual hybrid observations after each
thresholded action. GT is used only to score replay, never to choose an action.
"""

import csv
import json
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from sb3_contrib import RecurrentPPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from audit_hybrid_flow_policy import RUN, probability
from evaluate_sparse_flow_hybrid30 import image_paths
from flow_training_utils import EpisodeGrayCache
from hybrid_flow_env import HybridFlowReplayCore
from hybrid_quality_env import HybridQualityEnv
from memoized_box_flow import TrajectoryCache
from quality_env import LOCAL, REMOTE
from train_hybrid_30fps import (EVAL_SEEDS, TRAIN_NAMES, TRAIN_ROOT,
                                 VALIDATION_ROOTS, VAL_NAMES, episodes, load_data)


THRESHOLDS = (.40, .43, .46, .48, .50)
DEST = RUN / "frozen_threshold_replay"


def schmitt_action(mode, p, on, off):
    if not 0 <= off < on <= 1:
        raise ValueError("Schmitt thresholds require 0 <= off < on <= 1")
    if mode == LOCAL and p >= on:
        return REMOTE
    if mode == REMOTE and p <= off:
        return LOCAL
    return mode


def run(ep, profiles, provider, price, seed, policy, normalizer, cache,
        controller):
    core = HybridFlowReplayCore(ep.pts_ms, ep.available, ep.decision_indices,
                                *profiles, provider, price, seed,
                                tracker_factory=cache.factory if cache else None)
    obs, _ = core.reset(seed)
    states = tuple(torch.zeros(policy.lstm_hidden_state_shape, device=policy.device)
                   for _ in range(2))
    first, rows = True, []
    schmitt_mode = LOCAL
    while True:
        if isinstance(controller, (float, tuple)):
            p, states, _ = probability(policy, normalizer, obs, states, first)
            if isinstance(controller, tuple):
                on, off = controller
                schmitt_mode = schmitt_action(schmitt_mode, p, on, off)
                action = schmitt_mode
            else:
                action = REMOTE if p >= controller else LOCAL
        else:
            p = float("nan")
            action = LOCAL if controller == "always_local" else REMOTE
        before = obs
        obs, reward, done, info = core.step(action)
        rows.append({"episode": ep.video_id, "latency_seed": seed,
                     "controller": str(controller), "decision_key": info["decision_frame_key"],
                     "evaluation_key": info["evaluation_frame_key"],
                     "action": "REMOTE" if action == REMOTE else "LOCAL",
                     "p_remote": p, "observed_person_area": before[9],
                     "visible_source_route": info["visible_source_route"],
                     "visible_source_age_ms": info["visible_source_age_ms"],
                     "visible_macro_f1": info["visible_macro_f1"],
                     "remote_interval_price": info["remote_interval_price"],
                     "reward": reward})
        first = False
        if done:
            return rows


def summarize(rows):
    return {"reward": sum(r["reward"] for r in rows),
            "quality": sum(r["visible_macro_f1"] for r in rows)/len(rows),
            "remote_intervals": sum(r["action"] == "REMOTE" for r in rows),
            "switches": sum(a["action"] != b["action"]
                            for a, b in zip(rows, rows[1:])),
            "decisions": len(rows)}


def parity(ep, profiles, provider, price, seed, policy, normalizer, cache):
    """Real-data parity on a changing route, including each observation/reward."""
    a = HybridFlowReplayCore(ep.pts_ms, ep.available, ep.decision_indices,
                             *profiles, provider, price, seed)
    b = HybridFlowReplayCore(ep.pts_ms, ep.available, ep.decision_indices,
                             *profiles, provider, price, seed,
                             tracker_factory=cache.factory)
    oa, _ = a.reset(seed)
    ob, _ = b.reset(seed)
    np.testing.assert_allclose(oa, ob, rtol=0, atol=1e-7)
    for i in range(len(ep.decision_indices)-2):
        action = REMOTE if i % 3 != 1 else LOCAL
        oa, ra, da, ia = a.step(action)
        ob, rb, db, ib = b.step(action)
        np.testing.assert_allclose(oa, ob, rtol=0, atol=1e-7)
        if (ra, da, ia, a._visible_detections()) != (rb, db, ib, b._visible_detections()):
            raise AssertionError(f"LK cache parity failed: {ep.video_id} step {i}")


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def main():
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    DEST.mkdir(exist_ok=True)
    train = episodes((TRAIN_ROOT,), TRAIN_NAMES, "train")
    validation = episodes(VALIDATION_ROOTS, VAL_NAMES, "val")
    _, _, local, remote = load_data()
    profiles = local, remote
    price = float(json.loads((RUN / "protocol.json").read_text(encoding="utf-8"))[
        "price_per_remote_interval"])
    first = train[0]
    dummy = DummyVecEnv([lambda: HybridQualityEnv(first.pts_ms, first.available,
                                                  first.decision_indices, *profiles,
                                                  price=price, seed=10)])
    normalizer = VecNormalize.load(str(RUN / "vecnormalize.pkl"), dummy)
    normalizer.training = False
    normalizer.norm_reward = False
    model = RecurrentPPO.load(str(RUN / "recurrent_ppo"), device="cpu")
    model.policy.set_training_mode(False)
    print("TRAIN_ONLY", len(train), "episodes; price", price, flush=True)
    train_rows, train_summary = [], []
    train_gray = EpisodeGrayCache(image_paths((TRAIN_ROOT,)))
    for ep in train:
        provider = train_gray.provider(ep)
        cache = TrajectoryCache(ep, provider)
        before = time.perf_counter()
        parity(ep, profiles, provider, price, EVAL_SEEDS[0], model.policy,
               normalizer, cache)
        print("PARITY_OK", ep.video_id, "seconds", round(time.perf_counter()-before, 2),
              flush=True)
        for seed in EVAL_SEEDS:
            for controller in ("always_local", "always_remote", *THRESHOLDS):
                rows = run(ep, profiles, provider, price, seed, model.policy,
                           normalizer, cache, controller)
                train_rows.extend(rows)
                train_summary.append({"split": "train", "episode": ep.video_id,
                                      "latency_seed": seed, "controller": str(controller),
                                      **summarize(rows)})
        print("TRAIN_DONE", ep.video_id, "seconds", round(time.perf_counter()-before, 1),
              "cache_sources", len(cache.trajectories),
              "cache_results", cache.calculated,
              "cache_box_bytes_est", cache.estimated_bytes, flush=True)
        train_gray.episodes.pop(ep.video_id, None)
    write_csv(DEST / "train_timeline.csv", train_rows)
    write_csv(DEST / "train_summary.csv", train_summary)
    by_controller = {}
    for controller in ("always_local", "always_remote", *THRESHOLDS):
        selected = [r for r in train_summary if r["controller"] == str(controller)]
        by_controller[str(controller)] = {
            "mean_reward_per_decision": sum(r["reward"] for r in selected)/
                                        sum(r["decisions"] for r in selected),
            "mean_remote_share": sum(r["remote_intervals"] for r in selected)/
                                 sum(r["decisions"] for r in selected),
            "mean_switches_per_episode": sum(r["switches"] for r in selected)/len(selected)}
    write_csv(DEST / "train_controller_summary.csv",
              [{"controller": k, **v} for k, v in by_controller.items()])
    chosen = max(THRESHOLDS,
                 key=lambda t: (by_controller[str(t)]["mean_reward_per_decision"], t))
    protocol = {"checkpoint": str(RUN), "price": price, "threshold_candidates": THRESHOLDS,
                "selection": "maximum mean raw reward per decision on train only; ties prefer higher threshold",
                "chosen_threshold": chosen, "train_scores": by_controller,
                "validation_opened_for_selection": False,
                "cache": "RAM-only deterministic LK trajectories; modeled device delays unchanged"}
    (DEST / "frozen_selection.json").write_text(json.dumps(protocol, indent=2),
                                                 encoding="utf-8")
    print("FROZEN_THRESHOLD", chosen, "TRAIN_SCORES", by_controller, flush=True)
    val_gray = EpisodeGrayCache(image_paths(VALIDATION_ROOTS))
    val_rows, val_summary = [], []
    for ep in validation:
        provider = val_gray.provider(ep)
        cache = TrajectoryCache(ep, provider)
        before = time.perf_counter()
        parity(ep, profiles, provider, price, EVAL_SEEDS[0], model.policy,
               normalizer, cache)
        print("VALIDATION_PARITY_OK", ep.video_id, flush=True)
        for seed in EVAL_SEEDS:
            for controller in ("always_local", "always_remote", .50, chosen):
                rows = run(ep, profiles, provider, price, seed, model.policy,
                           normalizer, cache, controller)
                val_rows.extend(rows)
                val_summary.append({"split": "validation", "episode": ep.video_id,
                                    "latency_seed": seed, "controller": str(controller),
                                    **summarize(rows)})
        print("VALIDATION_DONE", ep.video_id,
              "seconds", round(time.perf_counter()-before, 1), flush=True)
        val_gray.episodes.pop(ep.video_id, None)
    write_csv(DEST / "validation_timeline.csv", val_rows)
    write_csv(DEST / "validation_summary.csv", val_summary)
    print("COMPLETE", DEST, flush=True)


if __name__ == "__main__":
    main()
