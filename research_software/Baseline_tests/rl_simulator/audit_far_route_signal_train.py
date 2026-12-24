"""Train-only causal-observation audit for remote benefit in the 30 FPS LK replay.

The target pairs whole-route LOCAL and REMOTE outcomes in the *next annotated
interval*. It is a routing proxy, not the marginal effect of switching a
hybrid trajectory. Observations come from the LOCAL route before that choice;
temporal features use only the preceding LOCAL observation in the same window.
No validation/test artifact is opened and no model is trained.
"""

from __future__ import annotations

import csv
import json
import statistics as stats
from collections import defaultdict
from pathlib import Path


HERE = Path(__file__).resolve().parent
ROOT = HERE / "runs" / "hybrid30_flow_21f_price004_multiseed_20261120"
OBS = HERE / "runs" / "hybrid30_flow_seed10_20261119_121047" / "observation_structure_audit" / "train_observations.csv"
TIMELINE = ROOT / "evaluation" / "train_timeline.csv"
DEST = ROOT / "far_route_signal_audit_train"
PRICE = .04
FAR_CUT = .046927575711850765  # pre-existing train-only person-area tertile
SOURCE_FEATURES = (
    "person_count", "person_area", "helmet_count", "helmet_confidence",
    "helmet_area", "helmet_present", "vest_count", "vest_confidence",
    "vest_area", "vest_present", "gloves_count", "gloves_confidence",
    "gloves_area", "gloves_present", "source_age_s", "publication_age_s",
    "pending_remote", "time_since_previous_decision_s",
)
TEMPORAL_BASES = ("person_area", "gloves_confidence", "gloves_area",
                  "gloves_count", "helmet_confidence", "vest_confidence")


def read(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def write(path, rows):
    if not rows:
        raise ValueError(f"Empty table: {path}")
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def source_video(episode):
    return episode.rsplit("_", 2)[0]


def source_index(frame_key):
    return int(frame_key.rsplit(":", 1)[1])


def auc(values, labels):
    pos = [v for v, y in zip(values, labels) if y]
    neg = [v for v, y in zip(values, labels) if not y]
    if not pos or not neg:
        return None
    return sum(1 if p > n else .5 if p == n else 0
               for p in pos for n in neg) / (len(pos)*len(neg))


def collect():
    observed = {}
    by_series = defaultdict(list)
    for row in read(OBS):
        if row["controller"] != "always_local":
            continue
        key = (row["episode"], int(row["latency_seed"]), row["frame_key"])
        if key in observed:
            raise ValueError(f"Duplicate LOCAL observation: {key}")
        observed[key] = row
        by_series[key[:2]].append(row)
    for series in by_series.values():
        series.sort(key=lambda r: source_index(r["frame_key"]))
    enriched = {}
    for (episode, seed), series in by_series.items():
        prior = None
        for row in series:
            key = (episode, seed, row["frame_key"])
            derived = {name: float(row[name]) for name in SOURCE_FEATURES}
            dt = float(row["time_since_previous_decision_s"])
            valid = prior is not None and 0 < dt < 5
            derived["trend_valid"] = int(valid)
            for name in TEMPORAL_BASES:
                derived[f"delta_{name}_per_s"] = (
                    (float(row[name])-float(prior[name]))/dt if valid else None)
            enriched[key] = derived
            prior = row
    paired = defaultdict(dict)
    for row in read(TIMELINE):
        if row["controller"] not in ("always_local", "always_remote"):
            continue
        if row["split"] != "train":
            raise ValueError("Non-train timeline row")
        key = (row["episode"], int(row["latency_seed"]), row["decision_key"])
        controller = row["controller"]
        if controller in paired[key]:
            raise ValueError(f"Duplicate static route: {key} {controller}")
        paired[key][controller] = row
    if len(paired) != 198 or set(paired) != set(enriched):
        raise ValueError("Train observation/interval keys do not align")
    result = []
    for key, pair in sorted(paired.items(), key=lambda item: (
            item[0][0], item[0][1], source_index(item[0][2]))):
        if set(pair) != {"always_local", "always_remote"}:
            raise ValueError(f"Missing static route: {key}")
        a, b = pair["always_local"], pair["always_remote"]
        if a["evaluation_key"] != b["evaluation_key"]:
            raise ValueError(f"Mismatched evaluation target: {key}")
        features = enriched[key]
        if abs(features["person_area"]-float(a["person_area"])) > 1e-10:
            raise ValueError(f"Observation mismatch: {key}")
        local = float(a["visible_macro_f1"])
        remote = float(b["visible_macro_f1"])
        gain = remote-local-PRICE
        result.append({"episode": key[0], "video": source_video(key[0]),
                       "latency_seed": key[1], "decision_key": key[2],
                       "evaluation_key": a["evaluation_key"],
                       "decision_index": source_index(key[2]),
                       "local_quality": local, "remote_quality": remote,
                       "net_gain": gain, "remote_favorable": int(gain > 1e-10),
                       "far_proxy": int(features["person_area"] <= FAR_CUT),
                       **features})
    return result


def unique_decisions(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[(row["episode"], row["decision_key"])].append(row)
    result = []
    feature_names = SOURCE_FEATURES + ("trend_valid",) + tuple(
        f"delta_{x}_per_s" for x in TEMPORAL_BASES)
    for (episode, decision), group in sorted(groups.items(), key=lambda item: (
            item[0][0], source_index(item[0][1]))):
        if len(group) != 3 or {r["latency_seed"] for r in group} != {101, 102, 103}:
            raise ValueError(f"Expected three latency seeds: {episode} {decision}")
        gain = stats.mean(r["net_gain"] for r in group)
        base = {"episode": episode, "video": source_video(episode),
                "decision_key": decision, "decision_index": source_index(decision),
                "net_gain_mean": gain, "remote_favorable_mean": int(gain > 1e-10),
                "favorable_seed_count": sum(r["remote_favorable"] for r in group),
                "far_proxy": int(stats.mean(r["person_area"] for r in group) <= FAR_CUT)}
        for name in feature_names:
            values = [r[name] for r in group if r[name] is not None]
            base[name] = stats.mean(values) if values else None
        result.append(base)
    if len(result) != 66:
        raise ValueError(f"Expected 66 unique decisions, got {len(result)}")
    return result


def comparisons(rows, subset):
    feature_names = SOURCE_FEATURES + tuple(f"delta_{x}_per_s" for x in TEMPORAL_BASES)
    result = []
    for name in feature_names:
        valid = [r for r in rows if r[name] is not None]
        yes = [r[name] for r in valid if r["remote_favorable_mean"]]
        no = [r[name] for r in valid if not r["remote_favorable_mean"]]
        labels = [r["remote_favorable_mean"] for r in valid]
        score = auc([r[name] for r in valid], labels)
        result.append({"subset": subset, "feature": name,
                       "n": len(valid), "positive": len(yes), "negative": len(no),
                       "mean_positive": stats.mean(yes) if yes else None,
                       "mean_negative": stats.mean(no) if no else None,
                       "median_positive": stats.median(yes) if yes else None,
                       "median_negative": stats.median(no) if no else None,
                       "auc_high_predicts_remote": score,
                       "auc_best_direction": max(score, 1-score) if score is not None else None,
                       "std": stats.pstdev(r[name] for r in valid) if valid else None})
    return result


def group_summary(rows, field):
    groups = defaultdict(list)
    for row in rows:
        groups[row[field]].append(row)
    result = []
    for key, group in sorted(groups.items()):
        result.append({"group": field, "value": key, "decisions": len(group),
                       "favorable": sum(r["remote_favorable_mean"] for r in group),
                       "gain_mean": stats.mean(r["net_gain_mean"] for r in group),
                       "area_mean": stats.mean(r["person_area"] for r in group),
                       "area_slope_mean": stats.mean(
                           r["delta_person_area_per_s"] for r in group
                           if r["delta_person_area_per_s"] is not None) if any(
                               r["delta_person_area_per_s"] is not None for r in group) else None})
    return result


def main():
    if DEST.exists():
        raise FileExistsError(f"Refusing to overwrite audit: {DEST}")
    rows = collect()
    unique = unique_decisions(rows)
    far = [r for r in unique if r["far_proxy"]]
    DEST.mkdir()
    write(DEST / "paired_intervals.csv", rows)
    write(DEST / "unique_decisions.csv", unique)
    write(DEST / "feature_comparison.csv", comparisons(unique, "all") +
          comparisons(far, "far_tertile"))
    write(DEST / "episode_summary.csv", group_summary(unique, "episode") +
          group_summary(far, "episode") + group_summary(unique, "video"))
    protocol = {"split": "train only", "price": PRICE, "far_area_cut": FAR_CUT,
                "far_cut_source": "pre-existing train-only area tertile",
                "latency_seeds": [101, 102, 103], "paired_rows": len(rows),
                "unique_decisions": len(unique), "far_unique_decisions": len(far),
                "feature_route": "always-local, pre-decision only",
                "target": "next annotated interval visible macro-F1, always-remote minus always-local minus price",
                "target_caveat": "two static whole-route trajectories, not exact hybrid switching effect",
                "temporal_caveat": "first decision in each independent window has no prior observation",
                "validation_used": False, "sealed_test_used": False,
                "source_observations": str(OBS), "source_timeline": str(TIMELINE)}
    (DEST / "protocol.json").write_text(json.dumps(protocol, indent=2), encoding="utf-8")
    print("AUDIT", "paired", len(rows), "unique", len(unique), "far", len(far),
          "far_favorable", sum(r["remote_favorable_mean"] for r in far),
          "output", DEST)


if __name__ == "__main__":
    main()
