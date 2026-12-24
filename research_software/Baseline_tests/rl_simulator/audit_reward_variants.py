"""Train-only counterfactual reward audit; does not alter PPO or simulator.

One decision per annotated frame is assumed only for this retrospective
comparison. Delays, failures and route transitions remain out of scope.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path

from audit_quality_by_class import specifications
from quality_env import CLASSES, load_frames, overlap, quality


PRICE = 0.05


@dataclass(frozen=True)
class Variant:
    name: str
    weights: tuple[float, ...]
    match: str = "hard_05"


VARIANTS = (
    Variant("current_macro_iou05", (1, 1, 1, 1)),
    Variant("gloves_x2_iou05", (1, 1, 1, 2)),
    Variant("gloves_x3_iou05", (1, 1, 1, 3)),
    Variant("helmet_1p5_gloves_x2_iou05", (1, 1.5, 1, 2)),
    Variant("macro_iou04", (1, 1, 1, 1), "hard_04"),
    Variant("gloves_x2_iou04", (1, 1, 1, 2), "hard_04"),
    Variant("macro_soft_iou", (1, 1, 1, 1), "soft"),
    Variant("gloves_x2_soft_iou", (1, 1, 1, 2), "soft"),
)


def class_score(truth, detections, name, match):
    gt = [item["box"] for item in truth if item["label"] == name]
    pred = sorted((item for item in detections if item["className"] == name),
                  key=lambda item: item["confidence"], reverse=True)
    if not gt and not pred:
        return 1.0
    used, credit = set(), 0.0
    for item in pred:
        best_iou, best_index = max(((overlap(item["xyxy"], box), index)
                                    for index, box in enumerate(gt) if index not in used),
                                   default=(0.0, -1))
        if match == "hard_05":
            contribution = float(best_iou >= 0.5)
        elif match == "hard_04":
            contribution = float(best_iou >= 0.4)
        elif match == "soft":
            # No credit below .1; linear partial credit until full credit at .5.
            contribution = min(1.0, max(0.0, (best_iou - 0.1) / 0.4))
        else:
            raise ValueError(match)
        if contribution > 0:
            used.add(best_index)
            credit += contribution
    return 2 * credit / (len(gt) + len(pred))


def score(frame, detections, variant):
    parts = [class_score(frame.truth, detections, name, variant.match)
             for name in CLASSES]
    return sum(weight * part for weight, part in zip(variant.weights, parts)) / sum(variant.weights)


def aggregate(rows, variant, scope, video="ALL", third="ALL"):
    gain = [float(row["net_gain"]) for row in rows]
    return {"variant": variant, "scope": scope, "video": video, "third": third,
            "frames": len(gain), "mean_gain": sum(gain) / len(gain),
            "net_sum_always_remote": sum(gain),
            "remote_better_frames": sum(value > 1e-9 for value in gain),
            "local_better_frames": sum(value < -1e-9 for value in gain),
            "tie_frames": sum(abs(value) <= 1e-9 for value in gain),
            "oracle_gain_sum": sum(max(0, value) for value in gain)}


def main():
    base = Path(__file__).resolve().parent.parent / "Video_ground_truth"
    output = Path(__file__).resolve().parent / "runs" / "reward_variants_train_v1"
    output.mkdir(parents=True, exist_ok=True)
    all_rows, summaries = [], []
    for root, video, local_file, remote_file in specifications(base):
        frames = load_frames(root, video, local_file, remote_file)
        for variant in VARIANTS:
            selected = []
            for index, frame in enumerate(frames):
                local = score(frame, frame.local, variant)
                remote = score(frame, frame.remote, variant)
                if variant.name == "current_macro_iou05":
                    assert abs(local - quality(frame.truth, frame.local)) < 1e-9
                    assert abs(remote - quality(frame.truth, frame.remote)) < 1e-9
                row = {"variant": variant.name, "video": video, "frame_key": frame.key,
                       "time_s": frame.time_ms / 1000, "frame_index": index,
                       "third": 1 + min(2, index * 3 // len(frames)),
                       "local_quality": local, "remote_quality": remote,
                       "quality_delta": remote - local,
                       "price": PRICE, "net_gain": remote - local - PRICE}
                selected.append(row)
                all_rows.append(row)
            summaries.append(aggregate(selected, variant.name, "video", video))
            for third in (1, 2, 3):
                subset = [row for row in selected if row["third"] == third]
                summaries.append(aggregate(subset, variant.name, "video_third", video, third))
    for variant in VARIANTS:
        selected = [row for row in all_rows if row["variant"] == variant.name]
        summaries.append(aggregate(selected, variant.name, "all_train"))
    assert len(all_rows) == 514 * len(VARIANTS)
    for filename, rows in (("train_variant_frames.csv", all_rows),
                           ("train_variant_summary.csv", summaries)):
        with (output / filename).open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)
    print("Train only; price =", PRICE, "; 514 frames; no validation/test")
    print("variant                                  mean_gain  remote_better  local_better  net_sum")
    for row in summaries:
        if row["scope"] == "all_train":
            print(f"{row['variant']:40} {row['mean_gain']:+9.4f}"
                  f" {row['remote_better_frames']:13} {row['local_better_frames']:13}"
                  f" {row['net_sum_always_remote']:+8.3f}")
    print("Outputs:", output)


if __name__ == "__main__":
    main()
