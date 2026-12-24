"""Train-only structural/empirical audit of the 22-feature 30 FPS observation.

No fitting or validation data. Separate identities guaranteed by source code
from correlations observed under three fixed train-only replay controllers.
"""

import csv
import json
import time

import cv2
import numpy as np
import torch
from sb3_contrib import RecurrentPPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from audit_hybrid_flow_policy import RUN, probability
from audit_schmitt_transition_state import NAMES
from evaluate_sparse_flow_hybrid30 import image_paths
from flow_training_utils import EpisodeGrayCache
from hybrid_flow_env import HybridFlowReplayCore
from hybrid_quality_env import HybridQualityEnv
from memoized_box_flow import TrajectoryCache
from quality_env import LOCAL, REMOTE
from replay_frozen_threshold_flow import schmitt_action, write_csv
from replay_schmitt_flow import profiles_from_baselines
from train_hybrid_30fps import EVAL_SEEDS, TRAIN_NAMES, TRAIN_ROOT, episodes


DEST = RUN / "observation_structure_audit"
CONTROLLERS = ("always_local", "always_remote", "schmitt_046_039")


def collect(ep, seed, controller, profiles, provider, cache, policy, normalizer):
    core = HybridFlowReplayCore(ep.pts_ms, ep.available, ep.decision_indices,
                                *profiles, provider, .07, seed,
                                tracker_factory=cache.factory)
    obs, _ = core.reset(seed)
    states = tuple(torch.zeros(policy.lstm_hidden_state_shape, device=policy.device)
                   for _ in range(2))
    first, previous = True, LOCAL
    rows = []
    while True:
        p, states, _ = probability(policy, normalizer, obs, states, first)
        if controller == "always_local":
            action = LOCAL
        elif controller == "always_remote":
            action = REMOTE
        else:
            action = schmitt_action(previous, p, .46, .39)
        current = core.decisions[core.position]
        rows.append({"episode": ep.video_id, "latency_seed": seed,
                     "controller": controller, "frame_key": core.frames[current].key,
                     "p_remote": p, "chosen_action": action,
                     **{name: float(value) for name, value in zip(NAMES, obs)}})
        obs, _, done, _ = core.step(action)
        previous, first = action, False
        if done:
            return rows


def summarize(rows):
    x = np.asarray([[row[name] for name in NAMES] for row in rows], dtype=np.float64)
    feature_stats = []
    for i, name in enumerate(NAMES):
        values = x[:, i]
        feature_stats.append({"feature": name, "index": i,
                              "min": float(values.min()), "max": float(values.max()),
                              "mean": float(values.mean()), "std": float(values.std()),
                              "zero_share": float(np.mean(values == 0)),
                              "distinct_exact": len(np.unique(values))})
    pairwise = []
    for i in range(len(NAMES)):
        for j in range(i+1, len(NAMES)):
            a, b = x[:, i], x[:, j]
            exact = bool(np.array_equal(a, b))
            corr = float(np.corrcoef(a, b)[0, 1]) if a.std() > 0 and b.std() > 0 else None
            if exact or corr is not None and abs(corr) >= .95:
                pairwise.append({"a": NAMES[i], "b": NAMES[j],
                                 "exact_equal": int(exact), "pearson": corr,
                                 "max_abs_difference": float(np.max(np.abs(a-b)))})
    tests = {
        "mode_equals_last_action": bool(np.array_equal(x[:, 1], x[:, 3])),
        "helmet_present_iff_count_positive": bool(np.array_equal(x[:, 13], (x[:, 10] > 0).astype(float))),
        "vest_present_iff_count_positive": bool(np.array_equal(x[:, 17], (x[:, 14] > 0).astype(float))),
        "gloves_present_iff_count_positive": bool(np.array_equal(x[:, 21], (x[:, 18] > 0).astype(float))),
        "source_remote_implies_source_available": bool(np.all(x[:, 7] <= x[:, 0])),
        "source_remote_differs_from_mode_count": int(np.sum(x[:, 7] != x[:, 1])),
        "pending_differs_from_mode_count": int(np.sum(x[:, 2] != x[:, 1])),
        "raw_matrix_rank": int(np.linalg.matrix_rank(x)),
        "centered_matrix_rank": int(np.linalg.matrix_rank(x-x.mean(axis=0))),
        "rows": len(rows),
        "controllers": CONTROLLERS,
        "latency_seeds": EVAL_SEEDS,
    }
    return feature_stats, pairwise, tests


def main():
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    if DEST.exists():
        raise FileExistsError(f"Refusing to overwrite existing audit: {DEST}")
    DEST.mkdir()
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
    gray = EpisodeGrayCache(image_paths((TRAIN_ROOT,)))
    rows = []
    for ep in train:
        begin = time.perf_counter()
        provider = gray.provider(ep)
        cache = TrajectoryCache(ep, provider)
        for seed in EVAL_SEEDS:
            for controller in CONTROLLERS:
                rows.extend(collect(ep, seed, controller, profiles, provider,
                                    cache, model.policy, normalizer))
        print("AUDITED", ep.video_id, "rows", len(rows),
              "seconds", round(time.perf_counter()-begin, 1), flush=True)
        gray.episodes.pop(ep.video_id, None)
    feature_stats, pairwise, tests = summarize(rows)
    if not all(tests[key] for key in (
            "mode_equals_last_action", "helmet_present_iff_count_positive",
            "vest_present_iff_count_positive", "gloves_present_iff_count_positive",
            "source_remote_implies_source_available")):
        raise AssertionError(f"Expected structural relationships failed: {tests}")
    write_csv(DEST / "train_observations.csv", rows)
    write_csv(DEST / "feature_stats.csv", feature_stats)
    if pairwise:
        write_csv(DEST / "high_correlation_pairs.csv", pairwise)
    (DEST / "invariants.json").write_text(json.dumps(tests, indent=2), encoding="utf-8")
    print("COMPLETE", DEST, "rank", tests["raw_matrix_rank"], "/22",
          "mode_source_mismatches", tests["source_remote_differs_from_mode_count"],
          flush=True)


if __name__ == "__main__":
    main()
