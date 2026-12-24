"""Break down PNG I/O, gray resize, pyramid build and LK cost on WSL CPU.

This is a host-side diagnostic, NOT an Android latency claim. It uses a small
fixed set of train frames only; no GT and no validation/test media are read.
"""

from __future__ import annotations

import csv
import json
import statistics
import time
from pathlib import Path

import cv2
import numpy as np

from sparse_box_flow import propagate
from train_hybrid_30fps import (HERE, TRAIN_NAMES, TRAIN_ROOT, episodes)


ROOT = HERE / "runs" / "hybrid30_seed10_20261119_085701"
SAMPLES = {"morning_B_allPPE_outbound_1200_1800": (60, 180, 300, 420),
           "morning_B_allPPE_return_750_1350": (60, 180, 300, 420),
           "morning_A_noVest_600_1050": (60, 180, 300, 420)}
SOURCE_AGE_FRAMES = 9
REPEATS = 3


def millis(start):
    return (time.perf_counter() - start) * 1000


def main():
    cv2.setNumThreads(1)
    paths = {row["frame_key"]: TRAIN_ROOT / row["image_path"]
             for row in csv.DictReader((TRAIN_ROOT / "frames.csv").open(encoding="utf-8", newline=""))}
    rows = []
    for ep in episodes((TRAIN_ROOT,), TRAIN_NAMES, "train"):
        if ep.video_id not in SAMPLES:
            continue
        for target in SAMPLES[ep.video_id]:
            source = target - SOURCE_AGE_FRAMES
            frames = [ep.available[i] for i in range(source, target + 1)]
            if not frames[0].remote:
                continue
            gray = []
            decode, resize, pyramid = [], [], []
            for frame in frames:
                begin = time.perf_counter()
                original = cv2.imread(str(paths[frame.key]), cv2.IMREAD_GRAYSCALE)
                decode.append(millis(begin))
                if original is None:
                    raise ValueError(f"Unreadable {frame.key}")
                begin = time.perf_counter()
                small = cv2.resize(original, None, fx=.5, fy=.5, interpolation=cv2.INTER_AREA)
                resize.append(millis(begin))
                gray.append(small)
                begin = time.perf_counter()
                cv2.buildOpticalFlowPyramid(small, (15, 15), 2)
                pyramid.append(millis(begin))
            # Warm up, then measure only LK/feature extraction, all data in RAM.
            propagate(frames[0].remote, gray, frames[0].width, frames[0].height, .5, False)
            flow = []
            for _ in range(REPEATS):
                begin = time.perf_counter()
                propagate(frames[0].remote, gray, frames[0].width, frames[0].height, .5, False)
                flow.append(millis(begin))
            rows.append({"episode": ep.video_id, "source_key": frames[0].key,
                         "target_key": frames[-1].key, "age_frames": SOURCE_AGE_FRAMES,
                         "boxes": len(frames[0].remote),
                         "decode_ms_per_frame": statistics.median(decode),
                         "resize_ms_per_frame": statistics.median(resize),
                         "pyramid_ms_per_frame": statistics.median(pyramid),
                         "flow_ms_10_frames": statistics.median(flow),
                         "flow_ms_per_transition_amortized": statistics.median(flow) / SOURCE_AGE_FRAMES})
    if len(rows) != 12:
        raise AssertionError(f"Unexpected benchmark sample count: {len(rows)}")
    ROOT.mkdir(parents=True, exist_ok=True)
    with (ROOT / "sparse_flow_stage_benchmark.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    for key in ("decode_ms_per_frame", "resize_ms_per_frame", "pyramid_ms_per_frame",
                "flow_ms_10_frames", "flow_ms_per_transition_amortized"):
        values = [r[key] for r in rows]
        print(key, "p50", round(float(np.median(values)), 3),
              "p95", round(float(np.percentile(values, 95)), 3))
    print("OUTPUT", ROOT / "sparse_flow_stage_benchmark.csv")


if __name__ == "__main__":
    main()
