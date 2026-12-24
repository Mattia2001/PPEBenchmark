"""Read-only parity smoke: Gym step vs existing closed-loop replay on validation.

No policy is fitted, and the validation videos are not used for selecting a
price or checkpoint. The frozen 1 Hz action trace is only a deterministic
input with which to check the new environment's timing and visible reward.
"""

from __future__ import annotations

import csv
from pathlib import Path

from hybrid_quality_env import HybridQualityEnv
from multiseed_real import load_data
from quality_env import LOCAL, REMOTE
from replay_30fps_candidate import CHECKPOINT, VIDEOS, video_pts_ms
from replay_hybrid_closed_loop import (LOCAL_FILE, REMOTE_FILE, available_frames,
                                        load_dense, simulate)


HERE = Path(__file__).resolve().parent
EXTENSION = HERE.parent / "Video_ground_truth" / "quality_transition_return_extension_v1"


def main():
    _, validation, local_profile, remote_profile = load_data()
    dense_by_video, annotated = load_dense(validation, EXTENSION)
    for spec in validation:
        pts = video_pts_ms(VIDEOS[spec.video_id])
        available, decisions = available_frames(spec, dense_by_video[spec.video_id], pts)
        ordered = tuple(sorted(decisions))
        frozen = {int(r["frame_key"].rsplit(":", 1)[1]):
                  REMOTE if r["requested"] == "REMOTE" else LOCAL
                  for r in csv.DictReader((CHECKPOINT /
                      f"{spec.video_id}_eval101_timeline.csv").open(encoding="utf-8", newline=""))}
        if set(frozen) != decisions - {0}:
            raise AssertionError("Frozen trace is missing decision frames")
        old_decisions, _, _ = simulate(
            pts, available, decisions, set(dense_by_video[spec.video_id]),
            annotated | {f.key for f in spec.frames}, (local_profile, remote_profile),
            lambda obs, state, start, index: (frozen[index], state), seed=101)
        env = HybridQualityEnv(pts, available, ordered, local_profile, remote_profile,
                               price=.07, seed=101)
        obs, info = env.reset(seed=101)
        if info["decision_frame_key"] != available[ordered[1]].key:
            raise AssertionError("First decision differs")
        total = 0.0
        for position, index in enumerate(ordered[1:-1]):
            observed = old_decisions[position]
            if abs(float(obs[9]) - observed["observed_person_area"]) > 1e-6:
                raise AssertionError(f"Observation differs at {available[index].key}")
            action = frozen[index]
            obs, reward, terminated, truncated, info = env.step(action)
            next_old = old_decisions[position + 1]
            expected = next_old["visible_macro_f1"] - (.07 if action == REMOTE else 0)
            if abs(reward - expected) > 1e-9:
                raise AssertionError(f"Reward differs at {info['evaluation_frame_key']}: {reward} vs {expected}")
            old_source_index = next_old["visible_source_index"]
            old_source_key = available[old_source_index].key if old_source_index >= 0 else None
            if info["visible_source_key"] != old_source_key:
                raise AssertionError(f"Visible source differs at {info['evaluation_frame_key']}")
            total += reward
        if not terminated or truncated:
            raise AssertionError("Episode did not end on the final annotated frame")
        print(spec.video_id, "steps", len(ordered) - 2,
              "frozen-trace reward", round(total, 6), "parity OK", flush=True)


if __name__ == "__main__":
    main()
