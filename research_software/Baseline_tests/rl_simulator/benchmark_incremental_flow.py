"""Host-only paired benchmark of batched incremental LK vs per-box LK."""

from __future__ import annotations

import csv
import statistics
import time

import cv2
import numpy as np

from benchmark_sparse_flow_stages import (ROOT, SAMPLES, SOURCE_AGE_FRAMES,
                                          TRAIN_NAMES, TRAIN_ROOT, episodes)
from incremental_box_flow import IncrementalBoxFlow
from quality_env import overlap
from sparse_box_flow import propagate


def ms(start):
    return (time.perf_counter() - start) * 1000


def main():
    cv2.setNumThreads(1)
    paths = {row["frame_key"]: TRAIN_ROOT / row["image_path"]
             for row in csv.DictReader((TRAIN_ROOT / "frames.csv").open(encoding="utf-8", newline=""))}
    results = []
    for ep in episodes((TRAIN_ROOT,), TRAIN_NAMES, "train"):
        if ep.video_id not in SAMPLES:
            continue
        for target in SAMPLES[ep.video_id]:
            source = target - SOURCE_AGE_FRAMES
            frames = [ep.available[i] for i in range(source, target + 1)]
            if not frames[0].remote:
                continue
            images = []
            for frame in frames:
                original = cv2.imread(str(paths[frame.key]), cv2.IMREAD_GRAYSCALE)
                if original is None:
                    raise ValueError(frame.key)
                images.append(cv2.resize(original, None, fx=.5, fy=.5,
                                         interpolation=cv2.INTER_AREA))
            reference, _ = propagate(frames[0].remote, images,
                                     frames[0].width, frames[0].height, .5, False)
            arrivals, steps, agreement = [], [], []
            for _ in range(3):
                tracker = IncrementalBoxFlow(frames[0].width, frames[0].height,
                                             scale=.5, capacity=20)
                for i in range(5):
                    tracker.push(source + i, images[i])
                begin = time.perf_counter()
                if not tracker.arrival(source, frames[0].remote):
                    raise AssertionError("Fresh source was rejected")
                arrivals.append(ms(begin))
                for i in range(5, len(images)):
                    tracker.push(source + i, images[i])
                    steps.append(tracker.last_step_ms)
                latest, _, _ = tracker.boxes()
                agreement.extend(overlap(a["xyxy"], b["xyxy"])
                                 for a, b in zip(reference, latest))
            results.append({"episode": ep.video_id, "source_key": frames[0].key,
                            "target_key": frames[-1].key, "boxes": len(reference),
                            "arrival_catchup_4_steps_ms_median": statistics.median(arrivals),
                            "per_tick_ms_median": statistics.median(steps),
                            "per_tick_ms_p95": float(np.percentile(steps, 95)),
                            "box_iou_with_per_box_reference_mean": statistics.mean(agreement)})
    if len(results) != 12:
        raise AssertionError(len(results))
    path = ROOT / "incremental_flow_benchmark.csv"
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=results[0].keys())
        writer.writeheader()
        writer.writerows(results)
    for column in ("arrival_catchup_4_steps_ms_median", "per_tick_ms_median",
                   "per_tick_ms_p95", "box_iou_with_per_box_reference_mean"):
        values = [r[column] for r in results]
        print(column, "median", round(float(np.median(values)), 3),
              "p95", round(float(np.percentile(values, 95)), 3))
    print("OUTPUT", path)


if __name__ == "__main__":
    main()
