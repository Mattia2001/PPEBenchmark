"""Train-video CV audit of causal temporal features; validation is read once.

This diagnostic does not change PPO observations or reward, and never loads
sealed test videos. Run with the PPE RL (WSL) Python environment.
"""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np

from audit_quality_by_class import specifications
from pilot_training import ReplaySpec
from predictability_audit import (Examples, FEATURE_NAMES, TEMPORAL_NAMES, Logistic,
                                  leave_one_video_out, make_examples,
                                  make_temporal_examples, metrics)
from quality_env import LOCAL, REMOTE, load_frames


def episodes(specs):
    return tuple(ReplaySpec(name, tuple(load_frames(root, name, local, remote)))
                 for root, name, local, remote in specs)


def horizon(data, count=3):
    """Target = mean net gain over the current and next two annotated frames."""
    gain = data.gain.copy()
    keep = np.zeros(len(gain), dtype=bool)
    for index in range(len(gain)):
        if index + count <= len(gain) and np.all(data.video[index:index + count] == data.video[index]):
            gain[index] = float(np.mean(data.gain[index:index + count]))
            keep[index] = True
    return Examples(data.x[keep], gain[keep], data.video[keep],
                    tuple(key for key, selected in zip(data.frame_key, keep) if selected))


def main():
    base = Path(__file__).resolve().parent.parent / "Video_ground_truth"
    train = episodes(specifications(base))
    a, e = base / "quality_frames_A_v1", base / "quality_frames_expanded_v1"
    validation = episodes([
        (a, "afternoon_A_allPPE_outbound", "local_npu_1794389633254.jsonl",
         "remote_yolo26n960_A_v1.jsonl"),
        (e, "afternoon_A_allPPE_return",
         "runs/local_yolo26n640_fp32_npu/predictions.jsonl",
         "runs/remote_yolo26n960_720p_jpeg80/predictions.jsonl"),
    ])
    assert len(train) == 7 and len(validation) == 2
    assert {ep.video_id for ep in train}.isdisjoint({ep.video_id for ep in validation})
    output = Path(__file__).resolve().parent / "runs" / "temporal_feature_audit_train_v1"
    output.mkdir(parents=True, exist_ok=True)
    records, prediction_rows = [], []
    for source, view in ((LOCAL, "previous_local"), (REMOTE, "previous_remote")):
        train_base = make_examples(train, source)
        train_temporal = make_temporal_examples(train, source)
        val_base = make_examples(validation, source)
        val_temporal = make_temporal_examples(validation, source)
        for original, expanded in ((train_base, train_temporal), (val_base, val_temporal)):
            assert np.array_equal(original.gain, expanded.gain)
            assert original.frame_key == expanded.frame_key
            assert np.allclose(original.x, expanded.x[:, :len(FEATURE_NAMES)])
        assert len(train_base.gain) == 507 and len(val_base.gain) == 113
        for target, transform in (("current_frame", lambda x: x),
                                  ("next_3_annotated", horizon)):
            for feature_set, tr, va in (("base_14", transform(train_base), transform(val_base)),
                                        ("base_plus_temporal_20", transform(train_temporal),
                                         transform(val_temporal))):
                columns = tuple(range(tr.x.shape[1]))
                candidates = []
                for reg in (0.1, 1.0, 10.0, 100.0):
                    oof = leave_one_video_out(tr, columns, reg)
                    report = metrics(tr, oof)
                    candidates.append((report["brier"], reg, report))
                _, reg, train_report = min(candidates, key=lambda x: x[0])
                model = Logistic(reg).fit(tr.x, tr.label)
                probability = model.predict_proba(va.x)
                prediction_rows.extend({"view": view, "target": target,
                                        "features": feature_set, "video": video,
                                        "frame_key": key, "probability": float(prob),
                                        "net_gain": float(gain), "remote_better": int(gain > 0)}
                                       for video, key, prob, gain in zip(
                                           va.video, va.frame_key, probability, va.gain))
                for video in np.unique(va.video):
                    mask = va.video == video
                    subset = Examples(va.x[mask], va.gain[mask], va.video[mask],
                                      tuple(key for key, selected in zip(va.frame_key, mask) if selected))
                    report = metrics(subset, probability[mask])
                    records.append({"view": view, "target": target,
                                    "features": feature_set, "selected_l2": reg,
                                    "train_oof_brier": train_report["brier"],
                                    "train_oof_auc": train_report["auc"],
                                    "validation_video": video, **report})
    with (output / "summary.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=records[0].keys())
        writer.writeheader()
        writer.writerows(records)
    with (output / "validation_predictions.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=prediction_rows[0].keys())
        writer.writeheader()
        writer.writerows(prediction_rows)
    print("Temporal features:", TEMPORAL_NAMES)
    print("No validation used for model selection; no test videos loaded.")
    print("view target features train_Brier train_AUC validation mean_AUC mean_Brier")
    for view in ("previous_local", "previous_remote"):
        for target in ("current_frame", "next_3_annotated"):
            for feature_set in ("base_14", "base_plus_temporal_20"):
                group = [r for r in records if (r["view"], r["target"], r["features"])
                         == (view, target, feature_set)]
                print(view, target, feature_set,
                      f"{group[0]['train_oof_brier']:.3f}", f"{group[0]['train_oof_auc']:.3f}",
                      ",".join(r["validation_video"] for r in group),
                      f"{np.mean([r['auc'] for r in group]):.3f}",
                      f"{np.mean([r['brier'] for r in group]):.3f}")
    print("Saved:", output / "summary.csv")


if __name__ == "__main__":
    main()
