"""Decompose 30 FPS LOCAL/REMOTE quality on paired annotated evaluation ticks.

This is a read-only diagnostic of the existing replays, not a price sweep or
policy fit. It compares independent always-local/always-remote trajectories
under the same latency seed. No quality is computed for unannotated ticks.
"""

from __future__ import annotations

import csv
from collections import defaultdict
from pathlib import Path

import numpy as np

from quality_env import overlap, quality
from train_hybrid_30fps import (EVAL_SEEDS, LOCAL_FILE, REMOTE_FILE, TRAIN_NAMES,
                                 TRAIN_ROOT, VALIDATION_ROOTS, VAL_NAMES,
                                 episodes, evaluate, load_data)


HERE = Path(__file__).resolve().parent
OUT = HERE / "runs" / "hybrid30_seed10_20261119_085701"
PRICE = .07


def class_counts(truth, detections, name):
    gt = [x["box"] for x in truth if x["label"] == name]
    pred = sorted((x for x in detections if x["className"] == name),
                  key=lambda x: x["confidence"], reverse=True)
    used, tp = set(), 0
    for item in pred:
        best = max(((overlap(item["xyxy"], box), i)
                    for i, box in enumerate(gt) if i not in used), default=(0, -1))
        if best[0] >= .5:
            used.add(best[1])
            tp += 1
    return tp, len(pred) - tp, len(gt) - tp


def main():
    _, _, lp, rp = load_data()
    pools = (("train", episodes((TRAIN_ROOT,), TRAIN_NAMES, "train")),
             ("validation", episodes(VALIDATION_ROOTS, VAL_NAMES, "val")))
    details = []
    for split, pool in pools:
        for ep in pool:
            by_key = {frame.key: frame for frame in ep.available.values()}
            for seed in EVAL_SEEDS:
                local = evaluate(ep, (lp, rp), PRICE, seed, "always_local")
                remote = evaluate(ep, (lp, rp), PRICE, seed, "always_remote")
                if [r["evaluation_key"] for r in local] != [r["evaluation_key"] for r in remote]:
                    raise AssertionError("Routes evaluate different GT ticks")
                for lrow, rrow in zip(local, remote):
                    target = by_key[lrow["evaluation_key"]]
                    q_local_same = quality(target.truth, target.local)
                    q_remote_same = quality(target.truth, target.remote)
                    q_local_visible = lrow["visible_macro_f1"]
                    q_remote_visible = rrow["visible_macro_f1"]
                    source_local = by_key.get(lrow["visible_source_key"])
                    source_remote = by_key.get(rrow["visible_source_key"])
                    det_local = source_local.local if source_local else ()
                    det_remote = source_remote.remote if source_remote else ()
                    row = {
                        "split": split, "episode": ep.video_id, "latency_seed": seed,
                        "evaluation_key": target.key,
                        "local_source_key": lrow["visible_source_key"],
                        "remote_source_key": rrow["visible_source_key"],
                        "local_age_ms": lrow["visible_source_age_ms"],
                        "remote_age_ms": rrow["visible_source_age_ms"],
                        "q_local_same": q_local_same,
                        "q_remote_same": q_remote_same,
                        "q_local_visible": q_local_visible,
                        "q_remote_visible": q_remote_visible,
                        "same_quality_gain": q_remote_same - q_local_same,
                        "visible_quality_gain": q_remote_visible - q_local_visible,
                        "price": PRICE,
                        "same_net_gain": q_remote_same - q_local_same - PRICE,
                        "visible_net_gain": q_remote_visible - q_local_visible - PRICE,
                        "local_temporal_loss": q_local_same - q_local_visible,
                        "remote_temporal_loss": q_remote_same - q_remote_visible,
                    }
                    # The identity below holds for each annotated tick, even
                    # if a source is missing: the visible quality is then zero.
                    if abs(row["visible_net_gain"] - (row["same_net_gain"] +
                            row["local_temporal_loss"] - row["remote_temporal_loss"])) > 1e-9:
                        raise AssertionError("Quality decomposition failed")
                    for name in ("person", "helmet", "safety_vest", "gloves"):
                        for route, det, same_det in (("local", det_local, target.local),
                                                     ("remote", det_remote, target.remote)):
                            tp, fp, fn = class_counts(target.truth, det, name)
                            row[f"{route}_{name}_tp"] = tp
                            row[f"{route}_{name}_fp"] = fp
                            row[f"{route}_{name}_fn"] = fn
                            row[f"{route}_{name}_pred_count"] = tp + fp
                            same_tp, same_fp, same_fn = class_counts(target.truth, same_det, name)
                            row[f"{route}_{name}_same_tp"] = same_tp
                            row[f"{route}_{name}_same_fp"] = same_fp
                            row[f"{route}_{name}_same_fn"] = same_fn
                        # Glove GT missed with box present is an IoU/localization
                        # miss; zero predicted gloves is an object-absence miss.
                        if name == "gloves":
                            for route, det in (("local", det_local), ("remote", det_remote)):
                                gt_count = sum(x["label"] == "gloves" for x in target.truth)
                                row[f"{route}_gloves_missed_with_prediction"] = (
                                    int(gt_count > 0 and row[f"{route}_gloves_fn"] > 0 and
                                        row[f"{route}_gloves_pred_count"] > 0))
                                row[f"{route}_gloves_missed_no_prediction"] = (
                                    int(gt_count > 0 and row[f"{route}_gloves_fn"] > 0 and
                                        row[f"{route}_gloves_pred_count"] == 0))
                    details.append(row)
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / "quality_decomposition.csv"
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=details[0].keys())
        writer.writeheader()
        writer.writerows(details)
    groups = defaultdict(list)
    for row in details:
        groups[(row["split"], row["episode"])].append(row)
    for (split, name), rows in groups.items():
        def mean(column):
            return float(np.mean([r[column] for r in rows]))
        def median_age(column):
            return float(np.median([r[column] for r in rows if r[column] is not None]))
        print(split, name, "ticks", len(rows),
              "same_gain", round(mean("same_quality_gain"), 4),
              "visible_gain", round(mean("visible_quality_gain"), 4),
              "net_visible", round(mean("visible_net_gain"), 4),
              "local_lag_loss", round(mean("local_temporal_loss"), 4),
              "remote_lag_loss", round(mean("remote_temporal_loss"), 4),
              "age_median_local/remote_ms", round(median_age("local_age_ms"), 1),
              round(median_age("remote_age_ms"), 1), flush=True)
    print("DETAILS", path)


if __name__ == "__main__":
    main()
