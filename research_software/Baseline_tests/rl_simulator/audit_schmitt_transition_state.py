"""One-step causal fork around LOCAL->REMOTE transitions of frozen Schmitt.

At the decision that activates REMOTE, fork the *same* replay state and
latency RNG: one branch executes REMOTE, the other LOCAL for one interval.
The LSTM state after consuming the current observation is identical in both
branches. At the following decision, any probability difference is therefore
due to the changed observation, not a different pre-observation hidden state.
Grouped Shapley values decompose the logit difference for the two observed
feature vectors; mixed vectors are diagnostic interventions, not real states.
"""

import copy
import json
import math
import time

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
from replay_frozen_threshold_flow import schmitt_action, write_csv
from replay_schmitt_flow import DEST as SCHMITT_DEST, profiles_from_baselines
from train_hybrid_30fps import (EVAL_SEEDS, TRAIN_NAMES, TRAIN_ROOT,
                                 VALIDATION_ROOTS, VAL_NAMES, episodes)


DEST = RUN / "schmitt_transition_state_audit"
NAMES = ("source_available", "mode_remote", "pending_remote", "last_action_remote",
         "time_since_previous_decision_s", "source_age_s", "publication_age_s",
         "source_remote", "person_count", "person_area",
         "helmet_count", "helmet_confidence", "helmet_area", "helmet_present",
         "vest_count", "vest_confidence", "vest_area", "vest_present",
         "gloves_count", "gloves_confidence", "gloves_area", "gloves_present")
GROUPS = {"control": (0, 1, 2, 3, 4, 7), "freshness": (5, 6),
          "person": (8, 9), "helmet": (10, 11, 12, 13),
          "vest": (14, 15, 16, 17), "gloves": (18, 19, 20, 21)}


def policy_probability(policy, normalizer, obs, states):
    p, next_states, _ = probability(policy, normalizer, obs,
                                    tuple(s.clone() for s in states), False)
    return p, next_states


def logit(p):
    p = min(max(p, 1e-8), 1-1e-8)
    return math.log(p/(1-p))


def attribution(policy, normalizer, local_obs, remote_obs, states):
    """Exact six-group Shapley on action logit + conditional single-feature swaps."""
    local_obs, remote_obs = np.asarray(local_obs), np.asarray(remote_obs)
    names = tuple(GROUPS)
    values = {}
    for mask in range(1 << len(names)):
        mixed = local_obs.copy()
        for bit, name in enumerate(names):
            if mask & (1 << bit):
                mixed[list(GROUPS[name])] = remote_obs[list(GROUPS[name])]
        p, _ = policy_probability(policy, normalizer, mixed, states)
        values[mask] = logit(p)
    n = len(names)
    group_rows = []
    for bit, name in enumerate(names):
        effect = 0.0
        for mask in range(1 << n):
            if mask & (1 << bit):
                continue
            size = mask.bit_count()
            weight = math.factorial(size)*math.factorial(n-size-1)/math.factorial(n)
            effect += weight*(values[mask | (1 << bit)]-values[mask])
        group_rows.append((name, effect))
    if abs(sum(v for _, v in group_rows) - (values[(1 << n)-1]-values[0])) > 1e-5:
        raise AssertionError("Shapley contributions do not close")
    feature_rows = []
    p_remote, _ = policy_probability(policy, normalizer, remote_obs, states)
    for i, name in enumerate(NAMES):
        swapped = remote_obs.copy()
        swapped[i] = local_obs[i]
        p_swapped, _ = policy_probability(policy, normalizer, swapped, states)
        feature_rows.append((name, float(remote_obs[i]-local_obs[i]),
                             p_remote-p_swapped))
    return group_rows, feature_rows


def episode_audit(ep, split, seed, provider, cache, profiles, price,
                  policy, normalizer, on, off):
    core = HybridFlowReplayCore(ep.pts_ms, ep.available, ep.decision_indices,
                                *profiles, provider, price, seed,
                                tracker_factory=cache.factory)
    obs, _ = core.reset(seed)
    states = tuple(torch.zeros(policy.lstm_hidden_state_shape, device=policy.device)
                   for _ in range(2))
    previous = LOCAL
    first = True
    transitions, groups, features = [], [], []
    while True:
        p_now, states_after, _ = probability(policy, normalizer, obs, states, first)
        action = schmitt_action(previous, p_now, on, off)
        before = np.asarray(obs, dtype=np.float64)
        if previous == LOCAL and action == REMOTE:
            # Preserve cached trajectories / image provider. Everything else,
            # including the latency RNG, is cloned before either action.
            memo = {id(cache): cache, id(provider): provider,
                    id(core.frames): core.frames, id(ep.available): ep.available}
            local_fork = copy.deepcopy(core, memo)
            remote_obs, _, done, remote_info = core.step(REMOTE)
            local_obs, _, local_done, local_info = local_fork.step(LOCAL)
            if done != local_done or remote_info["evaluation_frame_key"] != local_info["evaluation_frame_key"]:
                raise AssertionError("Counterfactual branches lost time alignment")
            if not done:
                p_remote, h_remote = policy_probability(policy, normalizer,
                                                        remote_obs, states_after)
                p_local, h_local = policy_probability(policy, normalizer,
                                                      local_obs, states_after)
                group_effects, feature_effects = attribution(
                    policy, normalizer, local_obs, remote_obs, states_after)
                prefix = {"split": split, "episode": ep.video_id, "latency_seed": seed,
                          "switch_key": remote_info["decision_frame_key"],
                          "next_key": remote_info["evaluation_frame_key"]}
                transitions.append({**prefix, "p_at_switch": p_now,
                                    "p_next_remote": p_remote, "p_next_local_fork": p_local,
                                    "action_effect_p": p_remote-p_local,
                                    "natural_local_drift_p": p_local-p_now,
                                    "remote_drop_p": p_remote-p_now,
                                    "actor_hidden_l2_at_next_before_obs": 0.0,
                                    "actor_hidden_l2_after_next_obs": float(
                                        torch.linalg.vector_norm(h_remote[0]-h_local[0])),
                                    "actor_cell_l2_after_next_obs": float(
                                        torch.linalg.vector_norm(h_remote[1]-h_local[1])),
                                    "remote_source_route": remote_info["visible_source_route"],
                                    "local_source_route": local_info["visible_source_route"],
                                    "remote_source_age_ms": remote_info["visible_source_age_ms"],
                                    "local_source_age_ms": local_info["visible_source_age_ms"],
                                    "p_below_off": int(p_remote <= off)})
                groups.extend({**prefix, "group": name, "shapley_logit": effect}
                              for name, effect in group_effects)
                features.extend({**prefix, "feature": name, "remote_minus_local_raw": delta,
                                 "conditional_delta_p": effect}
                                for name, delta, effect in feature_effects)
            obs = remote_obs
        else:
            obs, _, done, _ = core.step(action)
        states = states_after
        previous = action
        first = False
        if done:
            return transitions, groups, features


def main():
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    if DEST.exists():
        raise FileExistsError(f"Refusing to overwrite: {DEST}")
    DEST.mkdir()
    frozen = json.loads((SCHMITT_DEST / "frozen_selection.json").read_text(encoding="utf-8"))
    if frozen["chosen"] is None or frozen["price_per_interval"] != .07:
        raise ValueError("Expected frozen Schmitt selection at PRICE=.07")
    pair = frozen["chosen"]["controller"]
    on, off = next((on, off) for on, off in frozen["candidate_pairs"]
                   if str((on, off)) == pair)
    train = episodes((TRAIN_ROOT,), TRAIN_NAMES, "train")
    profiles = profiles_from_baselines()
    first = train[0]
    dummy = DummyVecEnv([lambda: HybridQualityEnv(first.pts_ms, first.available,
                                                  first.decision_indices, *profiles,
                                                  price=.07, seed=10)])
    normalizer = VecNormalize.load(str(RUN / "vecnormalize.pkl"), dummy)
    normalizer.training = False
    normalizer.norm_reward = False
    model = RecurrentPPO.load(str(RUN / "recurrent_ppo"), device="cpu")
    model.policy.set_training_mode(False)
    all_transitions, all_groups, all_features = [], [], []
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
                t, g, f = episode_audit(ep, split, seed, provider, cache,
                                        profiles, .07, model.policy, normalizer, on, off)
                all_transitions.extend(t)
                all_groups.extend(g)
                all_features.extend(f)
            print(split.upper(), ep.video_id, "transitions",
                  sum(r["episode"] == ep.video_id and r["split"] == split
                      for r in all_transitions),
                  "seconds", round(time.perf_counter()-start, 1), flush=True)
            gray.episodes.pop(ep.video_id, None)
        # Save train before examining the already-reused validation windows.
        if split == "train":
            for name, rows in (("train_transitions.csv", all_transitions),
                               ("train_group_shapley.csv", all_groups),
                               ("train_feature_ablation.csv", all_features)):
                if rows:
                    write_csv(DEST / name, rows)
    for name, rows in (("transitions.csv", all_transitions),
                       ("group_shapley.csv", all_groups),
                       ("feature_ablation.csv", all_features)):
        if rows:
            write_csv(DEST / name, rows)
    protocol = {"checkpoint": str(RUN), "schmitt_pair": [on, off],
                "latency_seeds": EVAL_SEEDS, "first_analysis_split": "train",
                "validation_previously_reused": True,
                "counterfactual": "one-step fork at same replay state/RNG; compare REMOTE vs LOCAL next observations under identical pre-observation LSTM state",
                "attribution": "exact six-group Shapley on action logit plus conditional single-feature swaps; mixed observations may be off-manifold",
                "ground_truth_used_for_attribution": False}
    (DEST / "protocol.json").write_text(json.dumps(protocol, indent=2), encoding="utf-8")
    print("COMPLETE", DEST, "transitions", len(all_transitions), flush=True)


if __name__ == "__main__":
    main()
