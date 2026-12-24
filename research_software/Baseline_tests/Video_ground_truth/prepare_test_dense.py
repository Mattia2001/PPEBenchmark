"""Extract one complete sealed-test video through its last CVAT frame.

This is structural preparation only: no prediction, quality score, or window
selection based on labels. The sparse source must have been generated from the
frozen split manifest and contains the existing CVAT step/grid.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

from prepare_transition_windows import ROOT, make_corpus


TEST_IDS = (
    "morning_A_allPPE_outbound",
    "morning_A_allPPE_return",
    "afternoon_B_allPPE_outbound",
    "afternoon_A_noGloves",
)


def prepare(video_id: str, sparse: Path, output: Path) -> int:
    if video_id not in TEST_IDS:
        raise ValueError(f"Not a frozen test ID: {video_id}")
    manifest = json.loads((sparse / "run_manifest.json").read_text(encoding="utf-8"))
    if manifest.get("splits") != ["test"] or video_id not in manifest.get("selected_videos", []):
        raise ValueError("Sparse source is not the matching frozen test split")
    with (sparse / "frames.csv").open(encoding="utf-8", newline="") as stream:
        rows = [row for row in csv.DictReader(stream) if row["video_id"] == video_id]
    indices = sorted(int(row["source_frame_index"]) for row in rows)
    if len(indices) < 2 or indices[0] != 0 or len(indices) != len(set(indices)):
        raise ValueError("Incomplete or duplicate CVAT grid")
    steps = {b-a for a, b in zip(indices, indices[1:])}
    if len(steps) != 1:
        raise ValueError("Nonuniform CVAT sampling step")
    last = indices[-1]
    print(f"FROZEN_TEST_EXTRACT {video_id} 0..{last} ({last+1} source frames)", flush=True)
    # A remote-only ZIP/JSONL may already exist in runs/ when disk pressure
    # requires preparing the NPU PNG corpus later. make_corpus refuses to
    # resume if a frame table or manifest is already present.
    return make_corpus(output, resume=output.exists(), ranges={video_id: ((0, last),)},
                       source_replays={video_id: sparse}, expected_split="test")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--video-id", choices=TEST_IDS, required=True)
    parser.add_argument("--sparse-root", type=Path, default=ROOT / "quality_test_sparse_v2")
    parser.add_argument("--output-root", type=Path, default=ROOT / "quality_test_dense_v1")
    args = parser.parse_args()
    destination = args.output_root / args.video_id
    print("TOTAL", prepare(args.video_id, args.sparse_root, destination), flush=True)
