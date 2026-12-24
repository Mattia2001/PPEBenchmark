"""Prepare a reproducible local replay set from videos and CVAT XML exports.

Only decodes video and ground truth; never invokes local or remote YOLO.
"""

from __future__ import annotations

import csv
import hashlib
import json
import re
import shutil
import subprocess
import zipfile
from collections import Counter
from pathlib import Path
from xml.etree import ElementTree as ET

from PIL import Image


CLASSES = {"person", "helmet", "safety_vest", "gloves"}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def cvat_boxes(path: Path):
    with zipfile.ZipFile(path) as archive:
        if archive.namelist() != ["annotations.xml"]:
            raise ValueError(f"Unexpected ZIP contents: {path}")
        root = ET.fromstring(archive.read("annotations.xml"))
    job = root.find("./meta/job")
    size = int(job.findtext("size"))
    match = re.fullmatch(r"step=(\d+)", job.findtext("frame_filter"))
    if not match:
        raise ValueError(f"Unsupported CVAT frame filter: {path}")
    step = int(match.group(1))
    if step < 1 or int(job.findtext("stop_frame")) != (size - 1) * step:
        raise ValueError(f"Invalid CVAT frame range: {path}")
    width = int(root.findtext("./meta/original_size/width"))
    height = int(root.findtext("./meta/original_size/height"))
    labels = {node.findtext("name") for node in root.findall("./meta/job/labels/label")}
    if labels != CLASSES:
        raise ValueError(f"Unexpected labels {labels}: {path}")
    boxes = []
    seen = set()
    for track in root.findall("track"):
        label = track.attrib["label"]
        for box in track.findall("box"):
            frame = int(box.attrib["frame"])
            if frame not in range(0, size * step, step):
                raise ValueError(f"Off-grid frame {frame}: {path}")
            key = (track.attrib["id"], frame)
            if key in seen:
                raise ValueError(f"Duplicate track/frame {key}: {path}")
            seen.add(key)
            if box.attrib.get("outside") == "1":
                continue
            if box.attrib.get("outside") != "0":
                raise ValueError(f"Unexpected outside flag: {path}")
            x1, y1, x2, y2 = (float(box.attrib[k]) for k in ("xtl", "ytl", "xbr", "ybr"))
            if not 0 <= x1 < x2 <= width or not 0 <= y1 < y2 <= height:
                raise ValueError(f"Invalid box on frame {frame}: {path}")
            boxes.append(dict(source_frame_index=frame, cvat_frame_index=frame // step,
                              track_id=track.attrib["id"], label=label,
                              xtl=x1, ytl=y1, xbr=x2, ybr=y2,
                              occluded=box.attrib.get("occluded", "0"), width=width, height=height))
    return size, step, width, height, boxes


def video_pts(path: Path):
    result = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0",
                             "-show_entries", "stream=width,height:frame=best_effort_timestamp_time",
                             "-show_frames", "-of", "json", str(path)],
                            capture_output=True, text=True, check=True)
    info = json.loads(result.stdout)
    pts = [float(frame["best_effort_timestamp_time"]) for frame in info["frames"]]
    if len(pts) != len(info["frames"]):
        raise ValueError(f"Missing PTS: {path}")
    return info["streams"][0], pts


def write_csv(path: Path, rows: list[dict], columns: list[str]):
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def prepare(data_root: Path, output_root: Path, video_ids: list[str] | None,
            splits: set[str] = frozenset({"train"}), verify_video_sha256: bool = True):
    data_root, output_root = data_root.resolve(), output_root.resolve()
    manifest_path = data_root / "split_manifest_v1.csv"
    with manifest_path.open(newline="", encoding="utf-8") as handle:
        source_rows = list(csv.DictReader(handle))
    if len(source_rows) != 13 or len({r["video_id"] for r in source_rows}) != 13:
        raise ValueError("Expected 13 unique manifest videos")
    selected = [r for r in source_rows if r["split"] in splits and
                (video_ids is None or r["video_id"] in video_ids)]
    if not selected or (video_ids is not None and {r["video_id"] for r in selected} != set(video_ids)):
        raise ValueError("Unknown video ID or split mismatch")
    if output_root.exists():
        raise FileExistsError(f"Choose a new output directory: {output_root}")
    if not shutil.which("ffmpeg") or not shutil.which("ffprobe"):
        raise RuntimeError("FFmpeg and FFprobe must be on PATH")
    # Validate all selected sources before writing any derived files.
    sources = []
    for row in selected:
        video = data_root / row["relative_path"]
        # Job 14/v1 was exported from the wrong afternoon video. Keep that
        # archive for provenance, but only job 16/v2 can be paired with test B.
        revision = 2 if row["split"] == "test" and row["video_id"] == "afternoon_B_allPPE_outbound" else 1
        archive = video.parent / f"{row['split']}_{row['video_id']}_annotations_v{revision}.zip"
        if not video.is_file() or not archive.is_file():
            raise FileNotFoundError((video, archive))
        if verify_video_sha256 and sha256_file(video).lower() != row["sha256"].lower():
            raise ValueError(f"Video hash mismatch: {video}")
        sources.append((row, video, archive, cvat_boxes(archive)))
    output_root.mkdir(parents=True)
    frame_rows, box_rows = [], []
    for row, video, archive, (size, step, width, height, boxes) in sources:
        stream, pts = video_pts(video)
        indices = list(range(0, size * step, step))
        if not pts or indices[-1] >= len(pts):
            raise ValueError(f"CVAT references frames beyond video: {video}")
        frame_dir = output_root / "frames" / row["video_id"]
        frame_dir.mkdir(parents=True)
        subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-i", str(video),
                        "-vf", rf"select=not(mod(n\,{step}))", "-fps_mode", "passthrough",
                        "-frames:v", str(size), str(frame_dir / "%06d.png")], check=True)
        images = sorted(frame_dir.glob("*.png"))
        if len(images) != size:
            raise ValueError(f"Expected {size} frames, found {len(images)}: {video}")
        with Image.open(images[0]) as first:
            if first.size != (width, height):
                raise ValueError(f"Orientation mismatch: {video}: {first.size} vs {(width, height)}")
        labeled = Counter(box["source_frame_index"] for box in boxes)
        for cvat_index, (source_index, image) in enumerate(zip(indices, images)):
            frame_rows.append(dict(split=row["split"], video_id=row["video_id"],
                                   source_video_sha256=row["sha256"].lower(),
                                   source_frame_index=source_index, cvat_frame_index=cvat_index,
                                   pts_seconds=pts[source_index],
                                   frame_key=f"{row['video_id']}:{source_index}",
                                   image_path=image.relative_to(output_root).as_posix(),
                                   width=width, height=height, annotated=True,
                                   gt_box_count=labeled[source_index]))
        for box in boxes:
            box_rows.append(dict(split=row["split"], video_id=row["video_id"],
                                 frame_key=f"{row['video_id']}:{box['source_frame_index']}", **box))
        print(f"{row['video_id']}: {size} frames, {len(boxes)} boxes")
    write_csv(output_root / "frames.csv", frame_rows,
              ["split", "video_id", "source_video_sha256", "source_frame_index",
               "cvat_frame_index", "pts_seconds", "frame_key", "image_path",
               "width", "height", "annotated", "gt_box_count"])
    write_csv(output_root / "ground_truth_boxes.csv", box_rows,
              ["split", "video_id", "frame_key", "source_frame_index", "cvat_frame_index",
               "track_id", "label", "xtl", "ytl", "xbr", "ybr", "occluded", "width", "height"])
    metadata = dict(schema_version=1, source_manifest_sha256=sha256_file(manifest_path),
                    selected_videos=[r["video_id"] for r in selected], splits=sorted(splits),
                    extraction="ffmpeg select every CVAT step; PNG; default autorotation",
                    annotation_zip_sha256={r["video_id"]: sha256_file(archive)
                                           for r, _, archive, _ in sources},
                    ffmpeg_version=subprocess.run(["ffmpeg", "-version"], capture_output=True,
                                                  text=True, check=True).stdout.splitlines()[0])
    (output_root / "run_manifest.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return len(frame_rows), len(box_rows)
