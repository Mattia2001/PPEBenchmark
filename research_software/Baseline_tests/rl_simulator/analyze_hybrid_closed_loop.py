"""Derive comparable visible-box utility from a hybrid replay summary.

The policy was trained with source-frame quality. This analysis deliberately
uses quality of the last *visible* boxes against the current annotated frame,
then subtracts the agreed price once per REMOTE decision interval. It is a
deployment-oriented validation metric, not the original training reward.
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("run", type=Path)
    args = parser.parse_args()
    protocol = json.loads((args.run / "protocol.json").read_text(encoding="utf-8"))
    if protocol["remote_price"] != "0.07 per REMOTE decision interval, not per remote request":
        raise ValueError("Unexpected price semantics")
    price = .07
    rows = list(csv.DictReader((args.run / "summary.csv").open(encoding="utf-8", newline="")))
    local = {(r["video"], r["eval_seed"]): r for r in rows if r["controller"] == "always_local"}
    output = []
    for row in rows:
        n = int(row["dense_decisions"])
        remote = int(row["remote_decision_intervals"])
        scored = int(row["visible_scored_decisions"])
        if n != scored or n < 1:
            raise ValueError("Every window decision must have current-frame GT and a visible box set")
        macro = float(row["visible_macro_f1_mean"])
        glove = float(row["visible_glove_f1_mean"])
        utility = macro - price * remote / n
        baseline = local[row["video"], row["eval_seed"]]
        local_utility = float(baseline["visible_macro_f1_mean"])
        output.append({
            "video": row["video"], "controller": row["controller"],
            "latency_seed": row["eval_seed"], "annotated_window_decisions": n,
            "visible_macro_f1": macro, "visible_glove_f1": glove,
            "remote_interval_share": remote / n,
            "visible_macro_f1_minus_remote_price": utility,
            "utility_delta_vs_always_local": utility - local_utility,
            "age_p95_ms_in_dense_windows": row["age_p95_ms"],
        })
    with (args.run / "visible_utility.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=output[0].keys())
        writer.writeheader()
        writer.writerows(output)
    groups = defaultdict(list)
    for row in output:
        groups[row["video"], row["controller"]].append(row)
    for (video, controller), records in groups.items():
        mean = lambda key: sum(r[key] for r in records) / len(records)
        print(video, controller, "utility", round(mean("visible_macro_f1_minus_remote_price"), 4),
              "delta-local", round(mean("utility_delta_vs_always_local"), 4),
              "glove F1", round(mean("visible_glove_f1"), 4),
              "remote share", round(mean("remote_interval_share"), 4))
    print("OUTPUT", args.run / "visible_utility.csv")


if __name__ == "__main__":
    main()
