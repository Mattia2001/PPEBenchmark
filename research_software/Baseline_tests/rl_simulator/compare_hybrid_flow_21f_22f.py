"""Matched post-fit 21f vs 22f replay and one-step REMOTE feedback audit.

Same 30 FPS event-time simulator, LK cache, PRICE and latency seeds. Each
checkpoint uses its own frozen VecNormalize. Validation is descriptive and
already reused; sealed test videos are not opened.
"""

import copy
import csv
import json
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from sb3_contrib import RecurrentPPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from audit_hybrid_flow_policy import RUN as RUN22
from audit_hybrid_flow_policy import probability
from evaluate_sparse_flow_hybrid30 import image_paths
from flow_training_utils import EpisodeGrayCache
from hybrid_flow_env import HybridFlowReplayCore
from hybrid_quality_env import HybridQualityEnv
from memoized_box_flow import TrajectoryCache
from observation_ablation import DropLastActionRemote, DROP_LAST_ACTION
from quality_env import LOCAL, REMOTE
from replay_frozen_threshold_flow import write_csv
from replay_schmitt_flow import profiles_from_baselines
from train_hybrid_30fps import (EVAL_SEEDS, TRAIN_NAMES, TRAIN_ROOT,
                                 VALIDATION_ROOTS, VAL_NAMES, episodes)


HERE = Path(__file__).resolve().parent
RUN21 = HERE / "runs" / "hybrid30_flow_21f_seed10_20261120"
DEST = RUN21 / "comparison_22f"


def load_agent(run, count, episode, profiles):
    if count == 21:
        factory = lambda: DropLastActionRemote(HybridQualityEnv(
            episode.pts_ms, episode.available, episode.decision_indices,
            *profiles, price=.07, seed=10))
    else:
        factory = lambda: HybridQualityEnv(
            episode.pts_ms, episode.available, episode.decision_indices,
            *profiles, price=.07, seed=10)
    normalizer = VecNormalize.load(str(run / "vecnormalize.pkl"),
                                   DummyVecEnv([factory]))
    normalizer.training = False
    normalizer.norm_reward = False
    model = RecurrentPPO.load(str(run / "recurrent_ppo"), device="cpu")
    model.policy.set_training_mode(False)
    if model.observation_space.shape != (count,):
        raise ValueError("Checkpoint observation dimensions do not match")
    return model.policy, normalizer


def projected(obs, count):
    raw = np.asarray(obs, dtype=np.float32)
    return np.delete(raw, DROP_LAST_ACTION) if count == 21 else raw


def p_and_state(policy, normalizer, obs, states, first, count):
    return probability(policy, normalizer, projected(obs, count), states, first)[:2]


def core_for(ep, profiles, provider, cache, seed):
    return HybridFlowReplayCore(ep.pts_ms, ep.available, ep.decision_indices,
                                *profiles, provider, .07, seed,
                                tracker_factory=cache.factory)


def replay(ep, profiles, provider, cache, seed, label, policy=None,
           normalizer=None, count=None):
    core = core_for(ep, profiles, provider, cache, seed)
    obs, _ = core.reset(seed)
    states = tuple(torch.zeros(policy.lstm_hidden_state_shape, device=policy.device)
                   for _ in range(2)) if policy else None
    first, rows = True, []
    while True:
        if policy:
            p, states = p_and_state(policy, normalizer, obs, states, first, count)
            action = REMOTE if p >= .5 else LOCAL
        else:
            p = float("nan")
            action = LOCAL if label == "always_local" else REMOTE
        before = obs
        obs, reward, done, info = core.step(action)
        rows.append({"episode": ep.video_id, "latency_seed": seed,
                     "controller": label, "decision_key": info["decision_frame_key"],
                     "evaluation_key": info["evaluation_frame_key"],
                     "action": "REMOTE" if action == REMOTE else "LOCAL",
                     "p_remote": p, "person_area": before[9],
                     "visible_source_route": info["visible_source_route"],
                     "visible_macro_f1": info["visible_macro_f1"],
                     "remote_price": info["remote_interval_price"],
                     "reward": reward})
        first = False
        if done:
            return rows


def probe_all_local(ep, profiles, provider, cache, seed, policy, normalizer, count):
    """At every all-local decision, fork REMOTE for exactly one interval."""
    core = core_for(ep, profiles, provider, cache, seed)
    obs, _ = core.reset(seed)
    states = tuple(torch.zeros(policy.lstm_hidden_state_shape, device=policy.device)
                   for _ in range(2))
    first, rows = True, []
    while True:
        p_now, states_after = p_and_state(policy, normalizer, obs, states,
                                          first, count)
        memo = {id(cache): cache, id(provider): provider,
                id(core.frames): core.frames, id(ep.available): ep.available}
        remote_fork = copy.deepcopy(core, memo)
        next_local, _, done, local_info = core.step(LOCAL)
        next_remote, _, remote_done, remote_info = remote_fork.step(REMOTE)
        if done != remote_done or local_info["evaluation_frame_key"] != remote_info["evaluation_frame_key"]:
            raise AssertionError("Probe forks are misaligned")
        if not done:
            local_p, _ = p_and_state(policy, normalizer, next_local,
                                     states_after, False, count)
            remote_p, _ = p_and_state(policy, normalizer, next_remote,
                                      states_after, False, count)
            rows.append({"episode": ep.video_id, "latency_seed": seed,
                         "model": f"{count}f", "decision_key": local_info["decision_frame_key"],
                         "next_key": local_info["evaluation_frame_key"],
                         "p_at_decision": p_now, "p_next_local": local_p,
                         "p_next_remote": remote_p,
                         "remote_minus_local_next_p": remote_p-local_p,
                         "remote_below_039": int(remote_p <= .39),
                         "local_source_route": local_info["visible_source_route"],
                         "remote_source_route": remote_info["visible_source_route"],
                         "person_area": obs[9]})
        obs, states, first = next_local, states_after, False
        if done:
            return rows


def main():
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    if DEST.exists():
        raise FileExistsError(f"Refusing to overwrite: {DEST}")
    if not (RUN21 / "fit_result.json").exists():
        raise ValueError("21f fit is not complete")
    DEST.mkdir()
    train = episodes((TRAIN_ROOT,), TRAIN_NAMES, "train")
    profiles = profiles_from_baselines()
    agents = {22: load_agent(RUN22, 22, train[0], profiles),
              21: load_agent(RUN21, 21, train[0], profiles)}
    all_replay, all_probe = [], []
    for split, pool, roots in (("train", train, (TRAIN_ROOT,)),
                               ("validation", None, VALIDATION_ROOTS)):
        if pool is None:
            pool = episodes(roots, VAL_NAMES, "val")
        gray = EpisodeGrayCache(image_paths(roots))
        for ep in pool:
            start = time.perf_counter()
            provider = gray.provider(ep)
            cache = TrajectoryCache(ep, provider)
            for seed in EVAL_SEEDS:
                for count in (22, 21):
                    policy, normalizer = agents[count]
                    all_replay.extend({"split": split, **r} for r in replay(
                        ep, profiles, provider, cache, seed, f"ppo_{count}f",
                        policy, normalizer, count))
                    all_probe.extend({"split": split, **r} for r in probe_all_local(
                        ep, profiles, provider, cache, seed, policy, normalizer, count))
                for label in ("always_local", "always_remote"):
                    all_replay.extend({"split": split, **r} for r in replay(
                        ep, profiles, provider, cache, seed, label))
            print(split.upper(), ep.video_id, "seconds",
                  round(time.perf_counter()-start, 1), flush=True)
            gray.episodes.pop(ep.video_id, None)
        write_csv(DEST / f"{split}_replay_timeline.csv",
                  [r for r in all_replay if r["split"] == split])
        write_csv(DEST / f"{split}_one_step_probe.csv",
                  [r for r in all_probe if r["split"] == split])
        print("SPLIT_SAVED", split, flush=True)
    protocol = {"model_22f": str(RUN22), "model_21f": str(RUN21),
                "price": .07, "latency_seeds": EVAL_SEEDS,
                "replay": "argmax P(REMOTE) at ~1 Hz, causal LK at 30 FPS",
                "probe": "all-local state at every decision, fork one interval REMOTE vs LOCAL using same RNG and pre-observation LSTM state",
                "validation_reused": True, "sealed_test_used": False}
    (DEST / "protocol.json").write_text(json.dumps(protocol, indent=2),
                                          encoding="utf-8")
    print("COMPLETE", DEST, flush=True)


if __name__ == "__main__":
    main()
