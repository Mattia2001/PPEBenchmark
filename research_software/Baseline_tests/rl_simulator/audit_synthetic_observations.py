"""Measure causal observation scales under the synthetic positive control."""

import csv
import argparse
from pathlib import Path

import numpy as np

from quality_env import LOCAL, Profile, QualityRoutingEnv, load_frames
from synthetic_positive_control import PRICE, SEED, choose_area_rule, episode


NAMES = (
    "has_source", "mode_remote", "remote_pending", "last_action_remote",
    "decision_interval_s", "source_age_s", "publication_age_s",
    "source_remote", "person_count", "person_area", "helmet_count",
    "helmet_confidence", "helmet_area", "helmet_present", "vest_count",
    "vest_confidence", "vest_area", "vest_present", "gloves_count",
    "gloves_confidence", "gloves_area", "gloves_present",
)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--real-train", action="store_true")
    args = parser.parse_args()
    local, remote = Profile((40.0,), (), 0.0), Profile((150.0,), (), 0.0)
    rows = []
    if args.real_train:
        from audit_quality_by_class import specifications
        base = Path(__file__).resolve().parent.parent / "Video_ground_truth"
        specs = [(name, tuple(load_frames(root, name, local_file, remote_file)))
                 for root, name, local_file, remote_file in specifications(base)]
    else:
        synthetic = [episode(f"synthetic_train_{i}", reverse=bool(i % 2),
                             turn=36 + (i % 4) * 4, ramp=18 + (i // 4) * 6,
                             strong_signal=True) for i in range(8)]
        specs = [(spec.video_id, spec.frames) for spec in synthetic]
    for name, frames in specs:
        env = QualityRoutingEnv(frames, local, remote, PRICE, SEED)
        obs, _ = env.reset(seed=SEED)
        for frame in frames[1:]:
            rows.append((name, frame.key, obs.copy()))
            action = LOCAL if args.real_train else choose_area_rule(obs, None, False)[0]
            obs, _, done, _, _ = env.step(action)
            if done:
                break
    matrix = np.asarray([r[2] for r in rows])
    filename = "real_train_local_observation_audit.csv" if args.real_train else "synthetic_observation_audit.csv"
    output = Path(__file__).resolve().parent / "runs" / filename
    with output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(("index", "name", "min", "max", "mean", "std", "zero_fraction"))
        for idx, name in enumerate(NAMES):
            x = matrix[:, idx]
            writer.writerow((idx, name, x.min(), x.max(), x.mean(), x.std(), np.mean(x == 0)))
            print(f"{idx:2d} {name:23s} {x.min():8.4f} {x.max():8.4f} {x.mean():8.4f} {x.std():8.4f}")
    print("rows", len(rows), "saved", output)


if __name__ == "__main__":
    main()
