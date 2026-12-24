"""Frame-by-frame train-only decomposition of remote minus local quality.

No validation/test video is loaded. Missing means missing from post-processed
predictions, not necessarily absent from the model's raw candidates.
"""

from __future__ import annotations

import argparse
import csv
from collections import Counter, defaultdict
from pathlib import Path

from audit_quality_by_class import specifications
from quality_env import CLASSES, load_frames, overlap, quality


def inspect_class(truth, detections, name, threshold=0.5):
    gt = [item["box"] for item in truth if item["label"] == name]
    pred = sorted((item for item in detections if item["className"] == name),
                  key=lambda item: item["confidence"], reverse=True)
    used = set()
    for item in pred:
        best_iou, best_index = max(((overlap(item["xyxy"], box), index)
                                    for index, box in enumerate(gt) if index not in used),
                                   default=(0.0, -1))
        if best_iou >= threshold:
            used.add(best_index)
    tp, fp, fn = len(used), len(pred) - len(used), len(gt) - len(used)
    f1 = 2 * tp / (2 * tp + fp + fn) if gt or pred else 1.0
    causes = Counter()
    for index, box in enumerate(gt):
        if index in used:
            continue
        if not pred:
            causes["no_class_candidate"] += 1
            continue
        best = max(overlap(item["xyxy"], box) for item in pred)
        if best >= threshold:
            causes["assignment_conflict"] += 1
        elif best >= 0.1:
            causes["overlap_below_0_5"] += 1
        else:
            causes["candidate_elsewhere"] += 1
    return f1, tp, fp, fn, causes


def run(output_dir):
    base = Path(__file__).resolve().parent.parent / "Video_ground_truth"
    output_dir.mkdir(parents=True, exist_ok=True)
    fields = ("video", "frame_key", "time_s", "class", "gt_count",
              "local_f1", "remote_f1", "delta_f1", "macro_contribution",
              "local_tp", "local_fp", "local_fn", "remote_tp", "remote_fp", "remote_fn",
              "local_no_class_candidate", "remote_no_class_candidate",
              "local_overlap_below_0_5", "remote_overlap_below_0_5",
              "local_candidate_elsewhere", "remote_candidate_elsewhere",
              "local_assignment_conflict", "remote_assignment_conflict")
    path = output_dir / "train_class_frame_contributions.csv"
    totals = defaultdict(float)
    frames_seen = 0
    frame_rows = []
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for root, video, local_file, remote_file in specifications(base):
            frames = load_frames(root, video, local_file, remote_file)
            for frame in frames:
                frames_seen += 1
                contributions = []
                for name in CLASSES:
                    local = inspect_class(frame.truth, frame.local, name)
                    remote = inspect_class(frame.truth, frame.remote, name)
                    delta = remote[0] - local[0]
                    contributions.append(delta / len(CLASSES))
                    row = {"video": video, "frame_key": frame.key,
                           "time_s": frame.time_ms / 1000, "class": name,
                           "gt_count": sum(item["label"] == name for item in frame.truth),
                           "local_f1": local[0], "remote_f1": remote[0],
                           "delta_f1": delta, "macro_contribution": delta / len(CLASSES),
                           "local_tp": local[1], "local_fp": local[2], "local_fn": local[3],
                           "remote_tp": remote[1], "remote_fp": remote[2], "remote_fn": remote[3]}
                    for label, detail in (("local", local[4]), ("remote", remote[4])):
                        for cause in ("no_class_candidate", "overlap_below_0_5",
                                      "candidate_elsewhere", "assignment_conflict"):
                            row[f"{label}_{cause}"] = detail[cause]
                            totals[(label, name, cause)] += detail[cause]
                    totals[(name, "delta")] += delta / len(CLASSES)
                    writer.writerow(row)
                assert abs(sum(contributions) -
                           (quality(frame.truth, frame.remote) - quality(frame.truth, frame.local))) < 1e-9
                frame_rows.append({"video": video, "frame_key": frame.key,
                                   "time_s": frame.time_ms / 1000,
                                   **{f"contribution_{name}": value
                                      for name, value in zip(CLASSES, contributions)},
                                   "quality_delta": sum(contributions),
                                   "net_gain_price_0_05": sum(contributions) - 0.05})
    assert frames_seen == 514
    frame_path = output_dir / "train_frame_net_gain.csv"
    with frame_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=frame_rows[0].keys())
        writer.writeheader()
        writer.writerows(frame_rows)
    print(f"Saved {frames_seen * len(CLASSES)} class/frame rows: {path}")
    print(f"Saved {frames_seen} frame summary rows: {frame_path}")
    print("Cumulative contribution to remote - local macro-F1 (no price):")
    for name in CLASSES:
        print(f"  {name:12} {totals[(name, 'delta')]:+8.3f}")
    print("Unmatched GT objects by cause (LOCAL / REMOTE):")
    for name in CLASSES:
        print(f"  {name}")
        for cause in ("no_class_candidate", "overlap_below_0_5",
                      "candidate_elsewhere", "assignment_conflict"):
            print(f"    {cause:24} {int(totals[('local', name, cause)]):4} / "
                  f"{int(totals[('remote', name, cause)]):4}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path,
                        default=Path(__file__).resolve().parent / "runs" / "quality_class_audit_train_v1")
    args = parser.parse_args()
    run(args.output_dir)


if __name__ == "__main__":
    main()
