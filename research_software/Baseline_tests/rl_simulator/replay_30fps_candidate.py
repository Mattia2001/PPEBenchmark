"""Trace-driven 30 FPS timing replay for the frozen 0.07 / seed-10 policy.

The policy is evaluated causally at annotated ~1 Hz decision times. Between
those times, real source-video PTS drive a scheduler-only replay. No boxes or
ground truth are fabricated for the unannotated camera frames.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import heapq
import json
import random
import shutil
import subprocess
from datetime import datetime
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from sb3_contrib import RecurrentPPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from multiseed_real import load_data
from pilot_training import EpisodePoolEnv, rollout
from quality_env import LOCAL, REMOTE


HERE = Path(__file__).resolve().parent
CHECKPOINT = HERE / "runs" / "multiseed_20261116_091400" / "train_seed_10"
VIDEOS = {
    "afternoon_A_allPPE_outbound": HERE.parent / "Video_ground_truth" / "Video pomeriggio" /
    "2026-11-03_15-55_scenaA_allPPE_2-8m_andata.mp4",
    "afternoon_A_allPPE_return": HERE.parent / "Video_ground_truth" / "Video pomeriggio" /
    "2026-11-03_16-00_scenaA_allPPE_8-2m_ritorno.mp4",
}
EVAL_SEED = 101


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def video_pts_ms(path):
    """Read timestamps, not pixels, from the actual validation video."""
    probe = shutil.which("ffprobe") or shutil.which("ffprobe.exe")
    if probe is None:
        raise RuntimeError("ffprobe or ffprobe.exe is required")
    argument = str(path)
    if probe.lower().endswith(".exe") and str(path).startswith("/mnt/"):
        argument = subprocess.check_output(["wslpath", "-w", str(path)], text=True).strip()
    output = subprocess.check_output([
        probe, "-v", "error", "-select_streams", "v:0", "-show_entries",
        "frame=best_effort_timestamp_time", "-of", "csv=p=0", argument,
    ], text=True)
    pts = [float(line.split(",", 1)[0]) * 1000 for line in output.splitlines()
           if line.split(",", 1)[0].strip()]
    if len(pts) < 2 or any(b <= a for a, b in zip(pts, pts[1:])):
        raise ValueError(f"Invalid video PTS: {path}")
    return pts


def policy_trace(model, normalizer, spec, local_profile, remote_profile, price):
    def choose(obs, state, episode_start):
        normalized = normalizer.normalize_obs(np.asarray(obs, dtype=np.float32)[None, :])[0]
        action, next_state = model.predict(
            normalized, state=state,
            episode_start=np.asarray([episode_start], dtype=bool), deterministic=True)
        return int(np.asarray(action).item()), next_state

    summary, rows = rollout(spec.frames, local_profile, remote_profile,
                            price, EVAL_SEED, choose)
    saved = list(csv.DictReader((CHECKPOINT / f"{spec.video_id}_eval101_timeline.csv")
                                .open(encoding="utf-8", newline="")))
    if len(rows) != len(saved) or any(
            a["frame_key"] != b["frame_key"] or a["requested"] != b["requested"]
            for a, b in zip(rows, saved)):
        raise AssertionError("Frozen policy trace differs from saved validation replay")
    actions = {0: LOCAL}
    for row in rows:
        actions[int(row["frame_key"].rsplit(":", 1)[1])] = (
            REMOTE if row["requested"] == "REMOTE" else LOCAL)
    return summary, rows, actions


def simulate(pts, actions, profiles, admission, seed=EVAL_SEED):
    """No queue: admit newest camera frame only if the chosen segment is idle.

    A local job already in flight can still publish during LOCAL->REMOTE
    handover, but no new local job is admitted after the switch. Once a remote
    result publishes, remote is the sole producer until a LOCAL decision.
    """
    if admission not in ("decision_only", "work_conserving"):
        raise ValueError(admission)
    if 0 not in actions or actions[0] != LOCAL:
        raise ValueError("First camera frame must be forced LOCAL")
    if max(actions) >= len(pts):
        raise ValueError("Decision beyond video frame count")
    rng = random.Random(seed)
    mode = LOCAL
    awaiting_remote = False
    busy = {LOCAL: False, REMOTE: False}
    events = []
    event_log, ticks = [], []
    serial = 0
    last_published_index = -1
    counters = {name: 0 for name in (
        "admitted_local", "admitted_remote", "busy_drop_local", "busy_drop_remote",
        "published_local", "published_remote", "discarded_stale",
        "discarded_mode", "failed", "switches", "completed_after_video")}

    def complete(until, after_video=False):
        nonlocal last_published_index, awaiting_remote
        while events and events[0][0] <= until:
            completed, _, index, route, failed = heapq.heappop(events)
            busy[route] = False
            if after_video:
                counters["completed_after_video"] += 1
                outcome = "after_video"
            elif failed:
                counters["failed"] += 1
                outcome = "failed"
            elif index <= last_published_index:
                counters["discarded_stale"] += 1
                outcome = "stale"
            elif route != mode and not (awaiting_remote and route == LOCAL):
                counters["discarded_mode"] += 1
                outcome = "mode_mismatch"
            else:
                last_published_index = index
                counters["published_remote" if route == REMOTE else "published_local"] += 1
                outcome = "published"
                if route == REMOTE:
                    awaiting_remote = False
            event_log.append({"time_ms": completed, "source_index": index,
                              "route": "REMOTE" if route else "LOCAL", "outcome": outcome})

    for index, now in enumerate(pts):
        complete(now)
        if index in actions and index != 0:
            new_mode = actions[index]
            if new_mode != mode:
                counters["switches"] += 1
                mode = new_mode
                awaiting_remote = mode == REMOTE
        accepted = ""
        if admission == "work_conserving" or index in actions:
            if busy[mode]:
                counters["busy_drop_remote" if mode == REMOTE else "busy_drop_local"] += 1
            else:
                delay, failed = profiles[mode].draw(rng)
                serial += 1
                heapq.heappush(events, (now + delay, serial, index, mode, failed))
                busy[mode] = True
                counters["admitted_remote" if mode == REMOTE else "admitted_local"] += 1
                accepted = "REMOTE" if mode == REMOTE else "LOCAL"
        age = now - pts[last_published_index] if last_published_index >= 0 else None
        ticks.append({"time_ms": now, "camera_index": index,
                      "mode": "REMOTE" if mode else "LOCAL", "decision": int(index in actions),
                      "admitted": accepted, "visible_source_index": last_published_index,
                      "age_ms": age})

    # Results after the final camera frame cannot improve this video overlay.
    complete(float("inf"), after_video=True)
    ages = np.asarray([row["age_ms"] for row in ticks if row["age_ms"] is not None])
    duration_s = (pts[-1] - pts[0]) / 1000
    summary = {"admission": admission, "camera_frames": len(pts),
               "duration_s": duration_s, "decision_ticks": len(actions),
               "camera_fps": (len(pts) - 1) / duration_s,
               **counters,
               "blank_frames": len(ticks) - len(ages),
               "age_median_ms": float(np.median(ages)) if len(ages) else None,
               "age_p95_ms": float(np.percentile(ages, 95)) if len(ages) else None,
               "age_max_ms": float(np.max(ages)) if len(ages) else None,
               "age_over_500ms_share": float(np.mean(ages > 500)) if len(ages) else None,
               "remote_requests_per_s": counters["admitted_remote"] / duration_s}
    return summary, ticks, event_log


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def plot(ticks, video_id, admission, destination):
    seconds = np.asarray([row["time_ms"] / 1000 for row in ticks])
    ages = np.asarray([np.nan if row["age_ms"] is None else row["age_ms"]
                       for row in ticks])
    route = [int(row["mode"] == "REMOTE") for row in ticks]
    fig, (top, bottom) = plt.subplots(2, 1, figsize=(11, 5), sharex=True,
                                      constrained_layout=True)
    top.step(seconds, route, where="post", color="#2563a6")
    top.set(yticks=(0, 1), yticklabels=("LOCAL", "REMOTE"), ylim=(-.2, 1.2),
            ylabel="Route")
    bottom.plot(seconds, ages, color="#b04e20", linewidth=.8)
    bottom.axhline(500, color="#555", linestyle="--", linewidth=.8)
    bottom.set(xlabel="Video time [s]", ylabel="Visible-source age [ms]")
    for axis in (top, bottom):
        axis.grid(alpha=.2)
    fig.suptitle(f"{video_id} · {admission} · camera PTS ~30 FPS")
    fig.savefig(destination, dpi=160)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=HERE / "runs" /
                        ("replay30fps_seed10_" + datetime.now().strftime("%Y%m%d_%H%M%S")))
    args = parser.parse_args()
    protocol = json.loads((CHECKPOINT.parent / "protocol.json").read_text(encoding="utf-8"))
    if float(protocol["price"]) != 0.07 or protocol["train_seeds"] != [10, 20, 30, 40, 50]:
        raise ValueError("Unexpected source checkpoint protocol")
    torch.set_num_threads(1)
    train, validation, local_profile, remote_profile = load_data()
    normalizer = VecNormalize.load(
        str(CHECKPOINT / "vecnormalize.pkl"),
        DummyVecEnv([lambda: EpisodePoolEnv(train, local_profile, remote_profile, .07, 10)]))
    normalizer.training = False
    normalizer.norm_reward = False
    model = RecurrentPPO.load(str(CHECKPOINT / "recurrent_ppo.zip"), device="cpu")
    model.policy.set_training_mode(False)
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "protocol.json").write_text(json.dumps({
        "candidate": "PRICE=0.07, train seed=10", "evaluation_latency_seed": EVAL_SEED,
        "checkpoint_sha256": sha256(CHECKPOINT / "recurrent_ppo.zip"),
        "normalizer_sha256": sha256(CHECKPOINT / "vecnormalize.pkl"),
        "decision_cadence": "annotated source frames, approximately 1 Hz",
        "camera_clock": "actual source-video frame PTS, approximately 30 FPS",
        "admissions": ["decision_only", "work_conserving"],
        "work_conserving_feedback": "open-loop: uses frozen 1 Hz policy action trace",
        "unknown_intermediate_detections_or_gt": "never generated or scored",
        "test_videos_used": [],
    }, indent=2), encoding="utf-8")
    summaries = []
    for spec in validation:
        pts = video_pts_ms(VIDEOS[spec.video_id])
        for frame in spec.frames:
            index = int(frame.key.rsplit(":", 1)[1])
            if index >= len(pts) or abs(pts[index] - frame.time_ms) > .6:
                raise AssertionError(f"Annotation PTS mismatch: {frame.key}")
        one_hz_summary, policy_rows, actions = policy_trace(
            model, normalizer, spec, local_profile, remote_profile, .07)
        write_csv(args.output / f"{spec.video_id}_policy_1hz.csv", policy_rows)
        for admission in ("decision_only", "work_conserving"):
            summary, ticks, events = simulate(
                pts, actions, (local_profile, remote_profile), admission)
            if admission == "decision_only" and (
                    summary["admitted_remote"] != one_hz_summary["remote_requests"] or
                    summary["switches"] != one_hz_summary["route_changes"]):
                raise AssertionError("1 Hz admission does not match reference routing")
            summaries.append({"video": spec.video_id, **summary,
                              "one_hz_reward_reference": one_hz_summary["reward"],
                              "remote_request_factor_vs_1hz":
                              summary["admitted_remote"] /
                              one_hz_summary["remote_requests"]})
            stem = f"{spec.video_id}_{admission}"
            write_csv(args.output / f"{stem}_camera_ticks.csv", ticks)
            write_csv(args.output / f"{stem}_events.csv", events)
            plot(ticks, spec.video_id, admission, args.output / f"{stem}.png")
            print("REPLAY", spec.video_id, admission, "fps", round(summary["camera_fps"], 2),
                  "local/remote", summary["admitted_local"], summary["admitted_remote"],
                  "age_p95_ms", round(summary["age_p95_ms"], 1), flush=True)
    write_csv(args.output / "summary.csv", summaries)
    print("OUTPUT", args.output, flush=True)


if __name__ == "__main__":
    main()
