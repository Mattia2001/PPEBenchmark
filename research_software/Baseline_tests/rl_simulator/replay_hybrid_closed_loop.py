"""Closed-loop hybrid replay of the frozen seed-10 policy on validation videos.

Decision clock: original annotated frames (~1 Hz). Camera/scheduler clock:
original video PTS (~30 FPS). Dense LOCAL and REMOTE detections are available
only in selected transition windows; elsewhere only the original 1 Hz replay
is available. Never invent a detection or score an unannotated frame.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import heapq
import json
import random
from datetime import datetime
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from sb3_contrib import RecurrentPPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from multiseed_real import load_data
from pilot_training import EpisodePoolEnv
from quality_env import LOCAL, REMOTE, load_frames, observation, overlap, quality
from replay_30fps_candidate import CHECKPOINT, EVAL_SEED, VIDEOS, sha256, video_pts_ms, write_csv


HERE = Path(__file__).resolve().parent
DENSE_ROOT = HERE.parent / "Video_ground_truth" / "quality_transition_windows_v1"
LOCAL_FILE = "runs/local_yolo26n640_fp32_npu/predictions.jsonl"
REMOTE_FILE = "runs/remote_yolo26n960_720p_jpeg80/predictions.jsonl"
PRICE = 0.07
EVAL_SEEDS = (101, 102, 103)


def class_f1(truth, detections, name):
    gt = [x["box"] for x in truth if x["label"] == name]
    pred = sorted((x for x in detections if x["className"] == name),
                  key=lambda x: x["confidence"], reverse=True)
    used, tp = set(), 0
    for item in pred:
        candidates = [(overlap(item["xyxy"], box), i)
                      for i, box in enumerate(gt) if i not in used]
        best = max(candidates, default=(0.0, -1))
        if best[0] >= .5:
            used.add(best[1])
            tp += 1
    fp, fn = len(pred) - tp, len(gt) - tp
    return 2 * tp / (2 * tp + fp + fn) if gt or pred else 1.0


def load_dense(validation, extension_root=None):
    rows = list(csv.DictReader((DENSE_ROOT / "frames.csv").open(encoding="utf-8", newline="")))
    annotated = {r["frame_key"] for r in rows if r["annotated"].lower() == "true"}
    by_video = {}
    for spec in validation:
        dense = load_frames(DENSE_ROOT, spec.video_id, LOCAL_FILE, REMOTE_FILE)
        by_video[spec.video_id] = {int(f.key.rsplit(":", 1)[1]): f for f in dense}
    if {name: len(items) for name, items in by_video.items()} != {
            "afternoon_A_allPPE_outbound": 301, "afternoon_A_allPPE_return": 452}:
        raise AssertionError("Unexpected dense transition coverage")
    if len(annotated) != 28:
        raise AssertionError("Unexpected annotated transition count")
    if extension_root is not None:
        extension_root = Path(extension_root)
        manifest = json.loads((extension_root / "run_manifest.json").read_text(encoding="utf-8"))
        if manifest["ranges_inclusive"] != {"afternoon_A_allPPE_return": [[1231, 1500]]}:
            raise AssertionError("Unexpected return-extension range")
        if (manifest["source_video_sha256"]["afternoon_A_allPPE_return"] !=
                json.loads((DENSE_ROOT / "run_manifest.json").read_text(encoding="utf-8"))
                ["source_video_sha256"]["afternoon_A_allPPE_return"]):
            raise AssertionError("Return-extension source video changed")
        extension_rows = list(csv.DictReader((extension_root / "frames.csv").open(
            encoding="utf-8", newline="")))
        extension = load_frames(extension_root, "afternoon_A_allPPE_return",
                                LOCAL_FILE, REMOTE_FILE)
        if len(extension) != 270 or len(extension_rows) != 270:
            raise AssertionError("Incomplete return extension")
        target = by_video["afternoon_A_allPPE_return"]
        for frame in extension:
            index = int(frame.key.rsplit(":", 1)[1])
            if index in target:
                raise AssertionError(f"Overlapping dense frame: {frame.key}")
            target[index] = frame
        if not set(range(990, 1501)).issubset(target):
            raise AssertionError("Return transition still has a dense gap")
        annotated.update(r["frame_key"] for r in extension_rows
                         if r["annotated"].lower() == "true")
        if len(annotated) != 37:
            raise AssertionError("Unexpected annotated count after extension")
    return by_video, annotated


def available_frames(spec, dense, pts):
    """Dense measurements replace matching old 1 Hz measurements, not GT."""
    available = {int(f.key.rsplit(":", 1)[1]): f for f in spec.frames}
    decisions = set(available)
    for index, frame in dense.items():
        if index in available:
            old = available[index]
            if old.key != frame.key or old.truth != frame.truth:
                raise AssertionError(f"Dense/1 Hz GT mismatch: {frame.key}")
        available[index] = frame
    for index, frame in available.items():
        if index >= len(pts) or abs(frame.time_ms - pts[index]) > 0.6:
            raise AssertionError(f"Source PTS mismatch: {frame.key}")
    if 0 not in decisions or len(decisions) != len(spec.frames):
        raise AssertionError("Missing/duplicate decision frames")
    return available, decisions


def simulate(pts, available, decisions, dense_indices, annotated_keys, profiles,
             chooser, seed=EVAL_SEED):
    """One-slot-per-backend, latest-frame admission; policy sees published boxes.

    `chooser(obs, state, episode_start, index)` returns `(action, next_state)`.
    No current-frame detection, GT, or future result is available to chooser.
    """
    if 0 not in decisions or 0 not in available or not dense_indices.issubset(available):
        raise ValueError("Incomplete decision or dense frame coverage")
    rng = random.Random(seed)
    mode, last_action, previous_decision = LOCAL, LOCAL, None
    state, episode_start = None, True
    busy = {LOCAL: False, REMOTE: False}
    pending_remote, awaiting_remote = False, False
    events, serial = [], 0
    visible_index, source = -1, None
    decisions_log, jobs, ticks = [], [], []

    def finish(until, after_video=False):
        nonlocal visible_index, source, pending_remote, awaiting_remote
        while events and events[0][0] <= until:
            when, _, index, route, failed, job = heapq.heappop(events)
            busy[route] = False
            if route == REMOTE:
                pending_remote = False
            if after_video:
                outcome = "after_video"
            elif failed:
                outcome = "failed"
            elif index <= visible_index:
                outcome = "stale"
            elif route != mode and not (awaiting_remote and route == LOCAL):
                outcome = "mode_mismatch"
            else:
                outcome = "published"
                visible_index = index
                source = (available[index], route, when)
                if route == REMOTE:
                    awaiting_remote = False
            job["completed_ms"] = when
            job["outcome"] = outcome

    for index, now in enumerate(pts):
        finish(now)
        if index in decisions and index != 0:
            obs = observation(available[index], source, now, mode,
                              pending_remote, last_action, previous_decision)
            action, state = chooser(np.asarray(obs, dtype=np.float32), state,
                                    episode_start, index)
            action = int(action)
            if action not in (LOCAL, REMOTE):
                raise ValueError(f"Invalid route: {action}")
            previous_mode = mode
            mode = action
            if mode != previous_mode:
                awaiting_remote = mode == REMOTE
            previous_decision, last_action, episode_start = now, mode, False
            frame = available[index]
            is_annotated = frame.key in annotated_keys
            q_local = quality(frame.truth, frame.local) if is_annotated else None
            q_remote = quality(frame.truth, frame.remote) if is_annotated else None
            visible_detections = ((source[0].local if source[1] == LOCAL else source[0].remote)
                                  if source is not None else ())
            decisions_log.append({
                "source_index": index, "frame_key": frame.key, "time_ms": now,
                "previous_mode": "REMOTE" if previous_mode else "LOCAL",
                "action": "REMOTE" if mode else "LOCAL",
                "visible_source_index": visible_index,
                "visible_source_route": ("REMOTE" if source[1] == REMOTE else "LOCAL")
                                        if source is not None else "NONE",
                "observed_person_area": obs[9], "observed_glove_confidence": obs[19],
                "pending_remote_before": int(pending_remote),
                "observed_source_age_ms": (now - pts[visible_index]
                                           if visible_index >= 0 else None),
                "dense_window": int(index in dense_indices),
                "annotated": int(is_annotated),
                "q_local_retrospective": q_local,
                "q_remote_retrospective": q_remote,
                "visible_macro_f1": (quality(frame.truth, visible_detections)
                                     if is_annotated and source is not None else None),
                "visible_glove_f1": (class_f1(frame.truth, visible_detections, "gloves")
                                     if is_annotated and source is not None else None),
                "net_advantage_retrospective": (q_remote - q_local - PRICE
                                                if is_annotated else None),
                "remote_interval_price": PRICE if mode == REMOTE else 0.0,
                "decision_quality_proxy_gain": ((q_remote - q_local - PRICE)
                                                if is_annotated and mode == REMOTE else
                                                0.0 if is_annotated else None),
            })
        # Index zero is forced LOCAL. Other camera frames hold the latest mode.
        if index in available and not busy[mode]:
            delay, failed = profiles[mode].draw(rng)
            serial += 1
            job = {"source_index": index, "frame_key": available[index].key,
                   "request_ms": now, "route": "REMOTE" if mode else "LOCAL",
                   "delay_ms": delay, "failed": int(failed), "dense_window": int(index in dense_indices),
                   "completed_ms": None, "outcome": None}
            jobs.append(job)
            heapq.heappush(events, (now + delay, serial, index, mode, failed, job))
            busy[mode] = True
            if mode == REMOTE:
                pending_remote = True
        if index in dense_indices:
            ticks.append({"source_index": index, "time_ms": now,
                          "mode": "REMOTE" if mode else "LOCAL",
                          "visible_source_index": visible_index,
                          "age_ms": now - pts[visible_index] if visible_index >= 0 else None})
    finish(float("inf"), after_video=True)
    return decisions_log, jobs, ticks


def summarize(video_id, controller, seed, decisions, jobs, ticks):
    window_decisions = [r for r in decisions if r["dense_window"]]
    window_jobs = [r for r in jobs if r["dense_window"]]
    ages = np.asarray([r["age_ms"] for r in ticks if r["age_ms"] is not None])
    scored = [r for r in window_decisions if r["annotated"]]
    full_scored = [r for r in decisions if r["annotated"]]
    visible_window = [r for r in scored if r["visible_macro_f1"] is not None]
    visible_all = [r for r in full_scored if r["visible_macro_f1"] is not None]
    return {
        "video": video_id, "controller": controller, "eval_seed": seed,
        "all_decisions": len(decisions),
        "all_remote_decision_intervals": sum(r["action"] == "REMOTE" for r in decisions),
        "all_switches": sum(r["action"] != r["previous_mode"] for r in decisions),
        "all_retrospective_scored_decisions": len(full_scored),
        "all_retrospective_proxy_gain_vs_local": sum(
            r["decision_quality_proxy_gain"] for r in full_scored),
        "all_visible_macro_f1_mean": float(np.mean([r["visible_macro_f1"] for r in visible_all]))
                                     if visible_all else None,
        "all_visible_glove_f1_mean": float(np.mean([r["visible_glove_f1"] for r in visible_all]))
                                     if visible_all else None,
        "dense_camera_frames": len(ticks), "dense_decisions": len(window_decisions),
        "remote_decision_intervals": sum(r["action"] == "REMOTE" for r in window_decisions),
        "dense_switches": sum(r["action"] != r["previous_mode"] for r in window_decisions),
        "admitted_local": sum(r["route"] == "LOCAL" for r in window_jobs),
        "admitted_remote": sum(r["route"] == "REMOTE" for r in window_jobs),
        "published_local": sum(r["route"] == "LOCAL" and r["outcome"] == "published"
                               for r in window_jobs),
        "published_remote": sum(r["route"] == "REMOTE" and r["outcome"] == "published"
                                for r in window_jobs),
        "discarded_stale": sum(r["outcome"] == "stale" for r in window_jobs),
        "discarded_mode": sum(r["outcome"] == "mode_mismatch" for r in window_jobs),
        "failed": sum(r["outcome"] == "failed" for r in window_jobs),
        "after_video": sum(r["outcome"] == "after_video" for r in window_jobs),
        "blank_camera_frames": len(ticks) - len(ages),
        "age_median_ms": float(np.median(ages)) if len(ages) else None,
        "age_p95_ms": float(np.percentile(ages, 95)) if len(ages) else None,
        "age_over_500ms_share": float(np.mean(ages > 500)) if len(ages) else None,
        "retrospective_scored_decisions": len(scored),
        "retrospective_proxy_gain_vs_local": sum(r["decision_quality_proxy_gain"] for r in scored),
        "visible_scored_decisions": len(visible_window),
        "visible_macro_f1_mean": float(np.mean([r["visible_macro_f1"] for r in visible_window]))
                                 if visible_window else None,
        "visible_glove_f1_mean": float(np.mean([r["visible_glove_f1"] for r in visible_window]))
                                 if visible_window else None,
        "remote_interval_price_total": sum(r["remote_interval_price"] for r in window_decisions),
    }


def plot_window(video_id, name, indices, ticks, decisions, destination):
    ticks = [r for r in ticks if r["source_index"] in indices]
    decisions = [r for r in decisions if r["source_index"] in indices]
    time = np.asarray([r["time_ms"] / 1000 for r in ticks])
    route = np.asarray([r["mode"] == "REMOTE" for r in ticks], dtype=int)
    age = np.asarray([r["age_ms"] if r["age_ms"] is not None else np.nan for r in ticks])
    fig, axes = plt.subplots(3, 1, figsize=(11, 6), sharex=True, constrained_layout=True)
    axes[0].step(time, route, where="post")
    axes[0].set(yticks=(0, 1), yticklabels=("LOCAL", "REMOTE"), ylim=(-.2, 1.2), ylabel="Route")
    axes[1].plot([r["time_ms"] / 1000 for r in decisions],
                 [r["observed_person_area"] for r in decisions], "o-", markersize=3)
    axes[1].set(ylabel="Observed person area")
    axes[2].plot(time, age, linewidth=.8)
    axes[2].axhline(500, linestyle="--", color="gray", linewidth=.8)
    axes[2].set(xlabel="Video time [s]", ylabel="Visible-source age [ms]")
    for axis in axes:
        axis.grid(alpha=.2)
    fig.suptitle(f"{video_id} · {name} · closed-loop seed 101")
    fig.savefig(destination, dpi=160)
    plt.close(fig)


def plot_full_decisions(video_id, closed, frozen, destination):
    """Show both decision traces; shade where intermediate detections exist."""
    fig, axes = plt.subplots(2, 1, figsize=(11, 5), sharex=True, constrained_layout=True)
    for rows, label, color in ((closed, "closed loop", "#bc4b20"),
                               (frozen, "frozen 1 Hz trace", "#2563a6")):
        time = [float(r["time_ms"]) / 1000 for r in rows]
        route = [int(r["action"] == "REMOTE") for r in rows]
        area = [float(r["observed_person_area"]) for r in rows]
        axes[0].step(time, route, where="post", label=label, color=color)
        axes[1].plot(time, area, "o-", markersize=2, linewidth=1, label=label, color=color)
    covered = [i for i, row in enumerate(closed) if int(row["dense_window"])]
    groups = []
    for i in covered:
        if not groups or i != groups[-1][-1] + 1:
            groups.append([i])
        else:
            groups[-1].append(i)
    for group in groups:
        begin = float(closed[group[0]]["time_ms"]) / 1000
        end = float(closed[group[-1]]["time_ms"]) / 1000
        for axis in axes:
            axis.axvspan(begin, end, color="#bcded1", alpha=.3)
    axes[0].set(yticks=(0, 1), yticklabels=("LOCAL", "REMOTE"),
                ylim=(-.2, 1.2), ylabel="Route")
    axes[1].set(xlabel="Video time [s]", ylabel="Observed person area")
    axes[0].legend(loc="lower right")
    for axis in axes:
        axis.grid(alpha=.2)
    fig.suptitle(f"{video_id} · seed 101 · shaded: dense inference available")
    fig.savefig(destination, dpi=160)
    plt.close(fig)


def plot_existing(root):
    for video_id in VIDEOS:
        rows = {}
        for name in ("closed_loop", "frozen_1hz_trace"):
            path = root / f"{video_id}_{name}_seed101_decisions.csv"
            rows[name] = list(csv.DictReader(path.open(encoding="utf-8", newline="")))
        plot_full_decisions(video_id, rows["closed_loop"], rows["frozen_1hz_trace"],
                            root / f"{video_id}_closed_vs_frozen_seed101_full.png")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=HERE / "runs" /
                        ("hybrid_closed_loop_" + datetime.now().strftime("%Y%m%d_%H%M%S")))
    parser.add_argument("--plot-existing", type=Path,
                        help="Create full-video comparison plots from an existing run")
    parser.add_argument("--return-extension-root", type=Path,
                        help="Add dense return frames 1231–1500 from the second runner tranche")
    args = parser.parse_args()
    if args.plot_existing:
        plot_existing(args.plot_existing)
        print("PLOTS", args.plot_existing, flush=True)
        return
    protocol = json.loads((CHECKPOINT.parent / "protocol.json").read_text(encoding="utf-8"))
    # The original 22-feature checkpoint predates explicit dwell fields in the
    # protocol; absent fields mean the pre-dwell baseline, not an error.
    if (protocol["price"] != PRICE or protocol.get("min_dwell_ms", 0) != 0 or
            protocol.get("observation_dimensions", 22) != 22):
        raise AssertionError("Unexpected checkpoint protocol")
    torch.set_num_threads(1)
    train, validation, local_profile, remote_profile = load_data()
    dense_by_video, annotated = load_dense(validation, args.return_extension_root)
    normalizer = VecNormalize.load(str(CHECKPOINT / "vecnormalize.pkl"), DummyVecEnv([
        lambda: EpisodePoolEnv(train, local_profile, remote_profile, PRICE, 10)]))
    normalizer.training, normalizer.norm_reward = False, False
    model = RecurrentPPO.load(str(CHECKPOINT / "recurrent_ppo.zip"), device="cpu")
    if model.observation_space.shape != (22,):
        raise AssertionError("Checkpoint does not accept the 22-feature observation")
    model.policy.set_training_mode(False)
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "protocol.json").write_text(json.dumps({
        "candidate": "PRICE=0.07, train seed=10, 22 features, no dwell",
        "checkpoint_sha256": sha256(CHECKPOINT / "recurrent_ppo.zip"),
        "normalizer_sha256": sha256(CHECKPOINT / "vecnormalize.pkl"),
        "dense_local_sha256": sha256(DENSE_ROOT / LOCAL_FILE),
        "dense_remote_sha256": sha256(DENSE_ROOT / REMOTE_FILE),
        "return_extension_root": str(args.return_extension_root) if args.return_extension_root else None,
        "return_extension_local_sha256": (sha256(args.return_extension_root / LOCAL_FILE)
                                          if args.return_extension_root else None),
        "return_extension_remote_sha256": (sha256(args.return_extension_root / REMOTE_FILE)
                                           if args.return_extension_root else None),
        "evaluation_latency_seeds": EVAL_SEEDS,
        "decision_clock": "original annotated source frames, approximately 1 Hz",
        "scheduler_clock": "actual original source-video PTS, approximately 30 FPS",
        "admission": "latest available camera frame when selected backend idle; no queue",
        "outside_dense_windows": "only existing 1 Hz predictions may be admitted",
        "quality": "visible box F1 against current annotated decision-frame GT; retrospective model-choice proxy separately; no unannotated-frame reward",
        "remote_price": "0.07 per REMOTE decision interval, not per remote request",
        "test_videos_used": [],
    }, indent=2), encoding="utf-8")
    all_summary = []
    for spec in validation:
        pts = video_pts_ms(VIDEOS[spec.video_id])
        dense = dense_by_video[spec.video_id]
        available, decisions = available_frames(spec, dense, pts)
        frozen = {int(r["frame_key"].rsplit(":", 1)[1]): (REMOTE if r["requested"] == "REMOTE" else LOCAL)
                  for r in csv.DictReader((CHECKPOINT / f"{spec.video_id}_eval101_timeline.csv").open(
                      encoding="utf-8", newline=""))}
        if set(frozen) != decisions - {0}:
            raise AssertionError("Frozen comparison trace has wrong decision keys")
        windows = {"outbound_transition": set(range(900, 1201))} if "outbound" in spec.video_id else {
            "return_start": set(range(0, 211)),
            "return_transition": set(range(990, 1501 if args.return_extension_root else 1231))}
        for seed in EVAL_SEEDS:
            def agent(obs, state, episode_start, index):
                norm = normalizer.normalize_obs(obs[None, :])[0]
                action, next_state = model.predict(norm, state=state,
                    episode_start=np.asarray([episode_start], dtype=bool), deterministic=True)
                return int(np.asarray(action).item()), next_state

            controllers = {
                "closed_loop": agent,
                "frozen_1hz_trace": lambda obs, state, start, index: (frozen[index], state),
                "always_local": lambda obs, state, start, index: (LOCAL, state),
                "always_remote": lambda obs, state, start, index: (REMOTE, state),
            }
            for name, chooser in controllers.items():
                decision_rows, jobs, ticks = simulate(pts, available, decisions, set(dense),
                                                      annotated | {f.key for f in spec.frames},
                                                      (local_profile, remote_profile),
                                                      chooser, seed)
                stem = f"{spec.video_id}_{name}_seed{seed}"
                summary = summarize(spec.video_id, name, seed, decision_rows, jobs, ticks)
                all_summary.append(summary)
                if name in ("closed_loop", "frozen_1hz_trace"):
                    write_csv(args.output / f"{stem}_decisions.csv", decision_rows)
                    write_csv(args.output / f"{stem}_jobs.csv", jobs)
                    write_csv(args.output / f"{stem}_ticks.csv", ticks)
                if name == "closed_loop" and seed == EVAL_SEEDS[0]:
                    for label, indices in windows.items():
                        plot_window(spec.video_id, label, indices, ticks, decision_rows,
                                    args.output / f"{stem}_{label}.png")
                print("REPLAY", spec.video_id, name, seed,
                      "remote intervals", summary["remote_decision_intervals"],
                      "switches", summary["dense_switches"],
                      "age p95", round(summary["age_p95_ms"], 1), flush=True)
    write_csv(args.output / "summary.csv", all_summary)
    plot_existing(args.output)
    print("OUTPUT", args.output, flush=True)


if __name__ == "__main__":
    main()
