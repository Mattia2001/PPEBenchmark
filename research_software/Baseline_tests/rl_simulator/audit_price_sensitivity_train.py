"""Train-only PRICE sensitivity from verified static 30 FPS + LK replays.

This changes only the accounting price, not boxes, latency, or PPO weights.
LOCAL and REMOTE are separate whole-route counterfactual trajectories, not
per-action returns in a hybrid policy. No validation/test files are read.
"""

import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
STATIC = HERE / "runs" / "hybrid30_seed10_20261119_085701" / "incremental_flow_env_train_ticks.csv"
REPLAY = HERE / "runs" / "hybrid30_flow_21f_seed10_20261120" / "comparison_22f" / "train_replay_timeline.csv"
DEST = HERE / "runs" / "hybrid30_flow_21f_seed10_20261120" / "price_sensitivity_train_20261120"
PRICES = (.035, .040, .045, .050, .055)
REFERENCE_PRICE = .07


def read_csv(path):
    with path.open(encoding="utf-8", newline="") as file:
        return list(csv.DictReader(file))


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def key(row):
    return row["episode"], int(row.get("seed", row.get("latency_seed"))), row["evaluation_key"]


def paired_intervals():
    static = read_csv(STATIC)
    groups = defaultdict(dict)
    for row in static:
        if row["split"] != "train":
            raise ValueError("Static audit contains non-train data")
        if row["mode"] in ("local", "remote_flow_device_cost"):
            k = key(row)
            if row["mode"] in groups[k]:
                raise ValueError(f"Duplicate static route: {k}")
            groups[k][row["mode"]] = row
    if len(groups) != 198 or any(set(pair) != {"local", "remote_flow_device_cost"}
                                  for pair in groups.values()):
        raise ValueError("Expected 198 complete LOCAL/REMOTE interval pairs")
    comparison = defaultdict(dict)
    for row in read_csv(REPLAY):
        if row["split"] != "train":
            raise ValueError("Comparison replay contains non-train data")
        if row["controller"] in ("always_local", "always_remote"):
            k = key(row)
            if row["controller"] in comparison[k]:
                raise ValueError(f"Duplicate comparison route: {k}")
            comparison[k][row["controller"]] = row
    if set(comparison) != set(groups):
        raise ValueError("Comparison/static interval keys do not match")
    result = []
    for k, pair in groups.items():
        local, remote = pair["local"], pair["remote_flow_device_cost"]
        if (abs(float(local["macro_f1"])-float(local["net_reward"])) > 1e-10 or
                abs(float(remote["macro_f1"])-float(remote["net_reward"])-
                    REFERENCE_PRICE) > 1e-10):
            raise ValueError(f"PRICE accounting does not match .07: {k}")
        if (abs(float(local["net_reward"])-float(comparison[k]["always_local"]["reward"])) > 1e-10 or
                abs(float(remote["net_reward"])-float(comparison[k]["always_remote"]["reward"])) > 1e-10):
            raise ValueError(f"Static/cached replay parity failed: {k}")
        source_area = float(comparison[k]["always_local"]["person_area"])
        result.append({"episode": k[0], "seed": k[1], "evaluation_key": k[2],
                       "source_frame_index": int(k[2].rsplit(":", 1)[1]),
                       "observed_person_area": source_area,
                       "local_quality": float(local["macro_f1"]),
                       "remote_quality": float(remote["macro_f1"]),
                       "gross_gain": float(remote["macro_f1"])-float(local["macro_f1"]),
                       "local_gloves_tp": int(local["gloves_tp"]),
                       "remote_gloves_tp": int(remote["gloves_tp"]),
                       "glove_gt": int(local["glove_gt"])})
    return sorted(result, key=lambda r: (r["episode"], r["seed"],
                                         r["source_frame_index"]))


def area_bin(area, cuts):
    if area <= cuts[0]:
        return "small_area_far_proxy"
    if area <= cuts[1]:
        return "middle_area"
    return "large_area_near_proxy"


def summary(rows, group_name, group_value):
    n = len(rows)
    gt = sum(r["glove_gt"] for r in rows)
    return {"group": group_name, "value": group_value, "price": rows[0]["price"],
            "intervals": n, "remote_favorable": sum(r["net_gain"] > 1e-10 for r in rows),
            "local_favorable": sum(r["net_gain"] < -1e-10 for r in rows),
            "ties": sum(abs(r["net_gain"]) <= 1e-10 for r in rows),
            "remote_favorable_share": sum(r["net_gain"] > 1e-10 for r in rows)/n,
            "gross_gain_mean": sum(r["gross_gain"] for r in rows)/n,
            "net_gain_mean": sum(r["net_gain"] for r in rows)/n,
            "local_glove_recall": sum(r["local_gloves_tp"] for r in rows)/gt if gt else None,
            "remote_glove_recall": sum(r["remote_gloves_tp"] for r in rows)/gt if gt else None}


def runs_for(rows):
    """Contiguous favorable annotated intervals, never inferred 30-FPS labels."""
    grouped = defaultdict(list)
    for row in rows:
        grouped[(row["episode"], row["seed"], row["price"])].append(row)
    runs = []
    for (episode, seed, price), selected in grouped.items():
        selected.sort(key=lambda r: r["source_frame_index"])
        current = []
        for row in selected + [None]:
            if row is not None and row["net_gain"] > 1e-10:
                current.append(row)
            elif current:
                runs.append({"episode": episode, "seed": seed, "price": price,
                             "start_evaluation_key": current[0]["evaluation_key"],
                             "end_evaluation_key": current[-1]["evaluation_key"],
                             "annotated_intervals": len(current),
                             "net_gain_mean": sum(r["net_gain"] for r in current)/len(current),
                             "person_area_start": current[0]["observed_person_area"],
                             "person_area_end": current[-1]["observed_person_area"]})
                current = []
    return runs


def main():
    if DEST.exists():
        raise FileExistsError(f"Refusing to overwrite: {DEST}")
    intervals = paired_intervals()
    cuts = tuple(float(x) for x in np.quantile(
        [r["observed_person_area"] for r in intervals], [1/3, 2/3]))
    if not cuts[0] < cuts[1]:
        raise ValueError("Person-area tertiles collapsed")
    expanded = []
    for base in intervals:
        for price in PRICES:
            gain = base["gross_gain"]-price
            expanded.append({**base, "price": price, "net_gain": gain,
                             "remote_favorable": int(gain > 1e-10),
                             "area_bin": area_bin(base["observed_person_area"], cuts)})
    summaries = []
    for price in PRICES:
        selected = [r for r in expanded if r["price"] == price]
        summaries.append(summary(selected, "all_train", "all"))
        for name in ("small_area_far_proxy", "middle_area", "large_area_near_proxy"):
            summaries.append(summary([r for r in selected if r["area_bin"] == name],
                                     "person_area_tertile", name))
        for episode in sorted({r["episode"] for r in selected}):
            summaries.append(summary([r for r in selected if r["episode"] == episode],
                                     "episode", episode))
    runs = runs_for(expanded)
    DEST.mkdir(parents=True)
    write_csv(DEST / "intervals_by_price.csv", expanded)
    write_csv(DEST / "summary_by_price.csv", summaries)
    write_csv(DEST / "favorable_runs.csv", runs)
    protocol = {"split": "train only", "prices": PRICES,
                "reference_price": REFERENCE_PRICE, "interval_pairs": len(intervals),
                "latency_seeds": sorted({r["seed"] for r in intervals}),
                "episodes": sorted({r["episode"] for r in intervals}),
                "observed_person_area_tertile_cuts": cuts,
                "price_definition": "macro-F1 points subtracted once per REMOTE decision interval",
                "static_route_caveat": "LOCAL and REMOTE are separate whole-route trajectories; interval gains are not exact marginal effects in a hybrid policy",
                "sealed_test_used": False, "validation_used": False}
    (DEST / "protocol.json").write_text(json.dumps(protocol, indent=2),
                                          encoding="utf-8")
    for row in summaries:
        if row["group"] == "all_train":
            print("PRICE", row["price"], "remote_favorable",
                  row["remote_favorable"], "/", row["intervals"],
                  "mean_net", round(row["net_gain_mean"], 4), flush=True)
    print("COMPLETE", DEST, "area_tertiles", cuts, flush=True)


if __name__ == "__main__":
    main()
