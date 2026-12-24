"""Frozen one-shot 30 FPS + LK test; refuse to score an incomplete test split.

No hyperparameter tuning, policy selection, or intermediate quality display.
Technical retries are allowed only before any result is inspected, with the
same checkpoint, videos, runners, scheduler, and scoring protocol.
"""

from __future__ import annotations

import csv
import hashlib
import json
import statistics
from pathlib import Path

import cv2
import numpy as np
import torch

from compare_hybrid_flow_21f_22f import load_agent, p_and_state
from evaluate_sparse_flow_hybrid30 import image_paths
from flow_training_utils import EpisodeGrayCache
from hybrid_flow_env import HybridFlowReplayCore
from memoized_box_flow import TrajectoryCache
from quality_env import LOCAL, REMOTE, overlap
from replay_frozen_threshold_flow import write_csv
from replay_schmitt_flow import profiles_from_baselines
from train_hybrid_30fps import EVAL_SEEDS, episodes


HERE = Path(__file__).resolve().parent
DATA = HERE.parent / "Video_ground_truth"
RUN = HERE / "runs" / "hybrid30_flow_21f_price004_multiseed_20261120"
CHECKPOINT = RUN / "seed10"
CORPUS = DATA / "quality_test_dense_v1"
DEST = RUN / "final_test_one_shot_v1"
TEST_IDS = (
    "morning_A_allPPE_outbound",
    "morning_A_allPPE_return",
    "afternoon_B_allPPE_outbound",
    "afternoon_A_noGloves",
)
ROUTES = ("price004_seed10", "always_local", "always_remote")
PRICE = .04
HASHES = {
    CHECKPOINT / "recurrent_ppo.zip": "802216ee8a4973720cd880e79a33eeb13627cac2db3a12909c65a1412495b130",
    CHECKPOINT / "vecnormalize.pkl": "aba0cd6e6576aae499921f0edbe6cbca117cb1a87153eb3378e5ea85eab7080b",
    DATA / "split_manifest_v1.csv": "1e98b5f8d9e94bfb865e8231bbd725c6c3e89e0735e5f3bc2affbb8c85468c77",
}
LOCAL_HASH = "a6dbc77ae77382c9cf2d96c4269a063fd5e4537f5f97f2d2d9db85867fa2a571"
REMOTE_HASH = "1d2aa9e26452c7413c279a018f050ef291f42b8d67dd60defc48161dc9a8b540"


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8*1024*1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def first_jsonl(path):
    with path.open(encoding="utf-8") as stream:
        return json.loads(stream.readline())


def preflight():
    if DEST.exists():
        raise FileExistsError(f"One-shot output already exists: {DEST}")
    for path, expected in HASHES.items():
        if sha256(path) != expected:
            raise ValueError(f"Frozen artifact hash changed: {path}")
    roots = []
    for name in TEST_IDS:
        root = CORPUS / name
        manifest = json.loads((root / "run_manifest.json").read_text(encoding="utf-8"))
        if manifest.get("split") != "test" or manifest.get("test_videos_used") != [name]:
            raise ValueError(f"Wrong test corpus identity: {root}")
        local = first_jsonl(root / "runs/local_yolo26n640_fp32_npu/predictions.jsonl")
        remote = first_jsonl(root / "runs/remote_yolo26n960_720p_jpeg80/predictions.jsonl")
        count = manifest["frame_count"]
        if (local.get("recordType") != "manifest" or local.get("frameCount") != count or
                local.get("backend") != "NPU" or
                local.get("artifactSha256", "").lower() != LOCAL_HASH):
            raise ValueError(f"Local runner identity mismatch: {name}")
        if (remote.get("recordType") != "manifest" or remote.get("frameCount") != count or
                remote.get("model", {}).get("modelSha256", "").lower() != REMOTE_HASH or
                remote.get("payload") != "720p JPEG80 Pillow bilinear replay surrogate"):
            raise ValueError(f"Remote runner identity mismatch: {name}")
        roots.append(root)
    return tuple(roots)


def glove_counts(truth, detections):
    gt = [box["box"] for box in truth if box["label"] == "gloves"]
    pred = sorted((box for box in detections if box["className"] == "gloves"),
                  key=lambda box: box["confidence"], reverse=True)
    used, tp = set(), 0
    for box in pred:
        best = max(((overlap(box["xyxy"], target), i)
                    for i, target in enumerate(gt) if i not in used),
                   default=(0.0, -1))
        if best[0] >= .5:
            used.add(best[1])
            tp += 1
    return tp, len(pred)-tp, len(gt)-tp


def replay(episode, profiles, provider, cache, seed, route, agent=None):
    core = HybridFlowReplayCore(episode.pts_ms, episode.available,
                                episode.decision_indices, *profiles, provider,
                                price=PRICE, seed=seed, tracker_factory=cache.factory)
    obs, _ = core.reset(seed)
    if agent:
        policy, normalizer = agent
        states = tuple(torch.zeros(policy.lstm_hidden_state_shape, device=policy.device)
                       for _ in range(2))
    else:
        states = None
    first, rows = True, []
    while True:
        if agent:
            p, states = p_and_state(policy, normalizer, obs, states, first, 21)
            action = REMOTE if p >= .5 else LOCAL
        else:
            p = None
            action = LOCAL if route == "always_local" else REMOTE
        obs, reward, done, info = core.step(action)
        target = core.frames[core.decisions[core.position]]
        tp, fp, fn = glove_counts(target.truth, core._visible_detections())
        if abs(reward - (info["visible_macro_f1"] - (PRICE if action == REMOTE else 0))) > 1e-10:
            raise AssertionError("Reward/visible-quality accounting mismatch")
        rows.append({"video": episode.video_id.rsplit("_", 2)[0],
                     "episode": episode.video_id, "latency_seed": seed,
                     "controller": route, "decision_key": info["decision_frame_key"],
                     "evaluation_key": info["evaluation_frame_key"],
                     "action": "REMOTE" if action == REMOTE else "LOCAL",
                     "p_remote": p, "visible_macro_f1": info["visible_macro_f1"],
                     "reward": reward, "gloves_tp": tp, "gloves_fp": fp,
                     "gloves_fn": fn, "visible_source_key": info["visible_source_key"],
                     "visible_source_route": info["visible_source_route"],
                     "visible_source_age_ms": info["visible_source_age_ms"],
                     "admitted_local": info["admitted_local_in_interval"],
                     "admitted_remote": info["admitted_remote_in_interval"]})
        first = False
        if done:
            return rows, core.failed


def summarize(rows, failures):
    n = len(rows)
    tp = sum(row["gloves_tp"] for row in rows)
    fn = sum(row["gloves_fn"] for row in rows)
    ages = [row["visible_source_age_ms"] for row in rows
            if row["visible_source_age_ms"] is not None]
    return {"video": rows[0]["video"], "episode": rows[0]["episode"],
            "latency_seed": rows[0]["latency_seed"], "controller": rows[0]["controller"],
            "decisions": n, "reward_sum": sum(row["reward"] for row in rows),
            "reward_mean": statistics.mean(row["reward"] for row in rows),
            "visible_macro_f1_mean": statistics.mean(row["visible_macro_f1"] for row in rows),
            "remote_intervals": sum(row["action"] == "REMOTE" for row in rows),
            "switches_after_first_decision": sum(a["action"] != b["action"]
                                                 for a, b in zip(rows, rows[1:])),
            "first_switch_from_forced_local": int(rows[0]["action"] == "REMOTE"),
            "gloves_tp": tp, "gloves_fp": sum(row["gloves_fp"] for row in rows),
            "gloves_fn": fn, "gloves_recall": tp/(tp+fn) if tp+fn else None,
            "admitted_local": sum(row["admitted_local"] for row in rows),
            "admitted_remote": sum(row["admitted_remote"] for row in rows),
            "failed_inferences": failures,
            "visible_age_median_ms": statistics.median(ages) if ages else None,
            "visible_age_p95_ms": float(np.percentile(ages, 95)) if ages else None}


def main():
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    roots = preflight()  # Refuse even a partial score if any of four inputs is absent.
    pool = episodes(roots, TEST_IDS, "test")
    if len(pool) != 4 or {ep.video_id.rsplit("_", 2)[0] for ep in pool} != set(TEST_IDS):
        raise ValueError("One complete episode per frozen test video is required")
    profiles = profiles_from_baselines()
    agent = load_agent(CHECKPOINT, 21, pool[0], profiles)
    gray = EpisodeGrayCache(image_paths(roots))
    timeline, summary = [], []
    for episode in pool:
        provider = gray.provider(episode)
        cache = TrajectoryCache(episode, provider)
        for seed in EVAL_SEEDS:
            for route in ROUTES:
                rows, failures = replay(episode, profiles, provider, cache, seed, route,
                                        agent if route == "price004_seed10" else None)
                timeline.extend(rows)
                summary.append(summarize(rows, failures))
        print("EPISODE_COMPLETE", episode.video_id, flush=True)
        gray.episodes.pop(episode.video_id, None)
    DEST.mkdir(parents=True)
    write_csv(DEST / "timeline.csv", timeline)
    write_csv(DEST / "summary.csv", summary)
    (DEST / "protocol.json").write_text(json.dumps({
        "split": "test", "video_ids": TEST_IDS, "controllers": ROUTES,
        "price": PRICE, "latency_seeds": EVAL_SEEDS,
        "checkpoint_sha256": HASHES[CHECKPOINT / "recurrent_ppo.zip"],
        "normalizer_sha256": HASHES[CHECKPOINT / "vecnormalize.pkl"],
        "first_interval": "forced LOCAL; not scored as a decision",
        "replay": "causal 30 FPS camera/LK, ~1 Hz decisions, work-conserving backend admission",
        "scoring": "visible macro-F1@IoU0.5 minus price per REMOTE interval",
    }, indent=2), encoding="utf-8")
    print("ONE_SHOT_COMPLETE", len(summary), "episode-seed-route summaries", flush=True)


if __name__ == "__main__":
    main()
