"""Descriptive statistics for the frozen P(REMOTE) audit; no model replay."""

from __future__ import annotations

import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from predictability_audit import auc


ROOT = (Path(__file__).resolve().parent / "runs" /
        "hybrid30_flow_seed10_20261119_121047" / "probability_audit")


def correlation(a, b):
    if len(a) < 3 or np.std(a) == 0 or np.std(b) == 0:
        return None
    return float(np.corrcoef(a, b)[0, 1])


def metrics(rows):
    p = np.asarray([float(row["p_remote"]) for row in rows])
    gain = np.asarray([float(row["static_route_net_gain"]) for row in rows])
    area = np.asarray([float(row["obs_person_area"]) for row in rows])
    label = (gain > 0).astype(int)
    result = {"n": len(rows), "remote_preferred_n": int((p >= .5).sum()),
              "gain_positive_n": int(label.sum()),
              "p_min": float(p.min()), "p_median": float(np.median(p)),
              "p_max": float(p.max()),
              "p_gain_positive_mean": float(p[label == 1].mean()) if label.any() else None,
              "p_gain_nonpositive_mean": float(p[label == 0].mean()) if (label == 0).any() else None,
              "area_min": float(area.min()), "area_max": float(area.max()),
              "p_area_correlation": correlation(p, area),
              "p_gain_correlation": correlation(p, gain)}
    score = auc(label, p)
    result["auc_for_static_gain_sign"] = float(score) if np.isfinite(score) else None
    return result


def main():
    rows = list(csv.DictReader((ROOT / "decisions.csv").open(encoding="utf-8", newline="")))
    groups = defaultdict(list)
    for row in rows:
        groups[(row["split"], row["episode"], row["latency_seed"])].append(row)
        groups[(row["split"], "ALL", row["latency_seed"])].append(row)
    summary = []
    for (split, episode, seed), members in sorted(groups.items()):
        item = {"split": split, "episode": episode, "latency_seed": int(seed),
                **metrics(members)}
        summary.append(item)
        print(split, episode, seed, "p_med", round(item["p_median"], 3),
              "p_max", round(item["p_max"], 3),
              "positive_gain", item["gain_positive_n"], "/", item["n"],
              "AUC", None if item["auc_for_static_gain_sign"] is None
                          else round(item["auc_for_static_gain_sign"], 3), flush=True)
    (ROOT / "descriptive_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
