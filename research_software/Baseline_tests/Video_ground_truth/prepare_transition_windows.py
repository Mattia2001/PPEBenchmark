"""Extract dense validation windows for paired NPU/remote quality replay.

No YOLO inference and no new ground truth. Original source-frame indices and
PTS are preserved; unannotated frames remain explicitly unannotated.
"""

from __future__ import annotations

import csv
import json
import subprocess
from pathlib import Path

from PIL import Image, ImageChops

from prepare_quality_frames import sha256_file, video_pts, write_csv


ROOT = Path(__file__).resolve().parent
RANGES = {
    # Seed-10 validation switch at source frame 1050 (~35 s).
    "afternoon_A_allPPE_outbound": ((900, 1200),),
    # Switches at source frames 90 (~3 s) and 1110 (~37 s).
    "afternoon_A_allPPE_return": ((0, 210), (990, 1230)),
}
TRAIN_RANGES = {
    # Include startup/near and the mid-to-far region, without extracting the
    # entire 87-second video while the laptop SSD is tight.
    "morning_B_allPPE_outbound": ((0, 180), (1200, 1800)),
    # Include startup/far and mid-to-near, where a return to LOCAL matters.
    "morning_B_allPPE_return": ((0, 300), (750, 1350)),
    # A contrasting PPE condition and lighting/location in the train split.
    "morning_A_noVest": ((600, 1050),),
}
SOURCE_REPLAY = {
    "afternoon_A_allPPE_outbound": ROOT / "quality_frames_A_v1",
    "afternoon_A_allPPE_return": ROOT / "quality_frames_expanded_v1",
}
TRAIN_SOURCE_REPLAY = {
    "morning_B_allPPE_outbound": ROOT / "quality_frames_v1",
    "morning_B_allPPE_return": ROOT / "quality_frames_expanded_v1",
    "morning_A_noVest": ROOT / "quality_frames_A_v1",
}
FRAME_COLUMNS = ("split", "video_id", "source_video_sha256", "source_frame_index",
                 "cvat_frame_index", "pts_seconds", "frame_key", "image_path",
                 "width", "height", "annotated", "gt_box_count")


def csv_rows(path):
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def make_corpus(output, resume=False, ranges=RANGES, source_replays=SOURCE_REPLAY,
                expected_split="val"):
    if output.exists() and not resume:
        raise FileExistsError(output)
    if resume and ((output / "frames.csv").exists() or (output / "run_manifest.json").exists()):
        raise ValueError("Only an incomplete extraction without manifests may be resumed")
    manifest = {row["video_id"]: row for row in csv_rows(ROOT / "split_manifest_v1.csv")}
    sources = []
    for video_id, video_ranges in ranges.items():
        item = manifest[video_id]
        if item["split"] != expected_split:
            raise ValueError(f"Unexpected split for {video_id}")
        video = ROOT / item["relative_path"]
        if sha256_file(video).lower() != item["sha256"].lower():
            raise ValueError(f"Source video hash mismatch: {video}")
        stream, pts = video_pts(video)
        indices = [index for first, last in video_ranges for index in range(first, last + 1)]
        if len(indices) != len(set(indices)) or max(indices) >= len(pts):
            raise ValueError(f"Invalid ranges for {video_id}")
        prior = source_replays[video_id]
        prior_frames = {int(row["source_frame_index"]): row for row in
                        csv_rows(prior / "frames.csv") if row["video_id"] == video_id}
        prior_boxes = [row for row in csv_rows(prior / "ground_truth_boxes.csv")
                       if row["video_id"] == video_id and
                       int(row["source_frame_index"]) in indices]
        sources.append((video_id, item, video, stream, pts, indices,
                        prior, prior_frames, prior_boxes))

    output.mkdir(parents=True, exist_ok=resume)
    frame_rows, box_rows = [], []
    for video_id, item, video, stream, pts, indices, prior, prior_frames, prior_boxes in sources:
        destination = output / "frames" / video_id
        destination.mkdir(parents=True, exist_ok=resume)
        if not any(destination.iterdir()):
            expression = "+".join(f"between(n\\,{first}\\,{last})"
                                  for first, last in ranges[video_id])
            subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-i", str(video),
                            "-vf", f"select={expression}", "-fps_mode", "passthrough",
                            "-frames:v", str(len(indices)), str(destination / "%06d.png")], check=True)
        images = sorted(destination.glob("*.png"))
        if len(images) != len(indices):
            raise ValueError(f"Expected {len(indices)} images, got {len(images)}")
        reference_size = (int(next(iter(prior_frames.values()))["width"]),
                          int(next(iter(prior_frames.values()))["height"]))
        for index, image in zip(indices, images):
            old = prior_frames.get(index)
            with Image.open(image) as new_image:
                if new_image.size != reference_size:
                    raise ValueError(f"Orientation/dimensions mismatch: {image}")
                if old:
                    with Image.open(prior / old["image_path"]) as old_image:
                        if ImageChops.difference(new_image.convert("RGB"),
                                                 old_image.convert("RGB")).getbbox():
                            raise ValueError(f"Prior annotated pixels differ: {video_id}:{index}")
            if old and abs(float(old["pts_seconds"]) - pts[index]) > 1e-5:
                raise ValueError(f"Prior PTS mismatch: {video_id}:{index}")
            frame_rows.append({
                "split": expected_split, "video_id": video_id,
                "source_video_sha256": item["sha256"].lower(),
                "source_frame_index": index,
                "cvat_frame_index": old["cvat_frame_index"] if old else "",
                "pts_seconds": pts[index], "frame_key": f"{video_id}:{index}",
                "image_path": image.relative_to(output).as_posix(),
                "width": reference_size[0], "height": reference_size[1],
                "annotated": bool(old), "gt_box_count": old["gt_box_count"] if old else "",
            })
        box_rows.extend(prior_boxes)
        print(f"{video_id}: {len(indices)} dense frames; {sum(i in prior_frames for i in indices)} annotated",
              flush=True)

    write_csv(output / "frames.csv", frame_rows, list(FRAME_COLUMNS))
    if box_rows:
        write_csv(output / "ground_truth_boxes.csv", box_rows, list(box_rows[0]))
    (output / "run_manifest.json").write_text(json.dumps({
        "schema_version": 1, "split": expected_split, "frame_count": len(frame_rows),
        "ranges_inclusive": ranges, "source_video_sha256": {
            video_id: item["sha256"].lower() for video_id, item, *_ in sources},
        "extraction": "ffmpeg selected original source-frame indices; upright lossless PNG",
        "annotated_frames": sum(bool(row["annotated"]) for row in frame_rows),
        "unannotated_frames_have_no_ground_truth": True,
        "test_videos_used": list(ranges) if expected_split == "test" else [],
    }, indent=2), encoding="utf-8")
    return len(frame_rows)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=ROOT / "quality_transition_windows_v1")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--return-extension", action="store_true",
                        help="Extract only return frames 1231–1500 into a separate corpus")
    parser.add_argument("--train-windows", action="store_true",
                        help="Extract the fixed train windows into a separate corpus")
    args = parser.parse_args()
    if args.return_extension and args.train_windows:
        parser.error("Choose only one extraction variant")
    selected = (TRAIN_RANGES if args.train_windows else
                {"afternoon_A_allPPE_return": ((1231, 1500),)} if args.return_extension else RANGES)
    if (args.return_extension or args.train_windows) and args.output.resolve() == (ROOT / "quality_transition_windows_v1").resolve():
        parser.error("This variant requires a distinct --output")
    sources = TRAIN_SOURCE_REPLAY if args.train_windows else SOURCE_REPLAY
    split = "train" if args.train_windows else "val"
    print("TOTAL", make_corpus(args.output.resolve(), resume=args.resume, ranges=selected,
                               source_replays=sources, expected_split=split), flush=True)
