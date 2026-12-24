"""Build a sealed-test Termux replay ZIP without storing intermediate PNGs.

The same Pillow bilinear 720p/JPEG80 encoding as termux_remote_quality.prepare
is applied to FFmpeg-decoded RGB frames. Existing sparse CVAT frames are used
only for pixel-identity checks; their labels are never read or scored here.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import subprocess
import zipfile
from pathlib import Path

from PIL import Image, ImageChops

from termux_remote_quality import MODEL_ID, EXPECTED_SHA256


ROOT = Path(__file__).resolve().parent
VIDEO_ID = "afternoon_B_allPPE_outbound"
SPARSE = ROOT / "quality_test_sparse_v2"
SPLIT = ROOT / "split_manifest_v1.csv"


def rows(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def prepare(archive: Path, max_frames: int | None = None) -> None:
    split = next(r for r in rows(SPLIT) if r["video_id"] == VIDEO_ID)
    if split["split"] != "test":
        raise ValueError("Not a frozen test video")
    sparse_manifest = json.loads((SPARSE / "run_manifest.json").read_text(encoding="utf-8"))
    if sparse_manifest.get("splits") != ["test"] or VIDEO_ID not in sparse_manifest.get("selected_videos", []):
        raise ValueError("Sparse replay does not contain the frozen test video")
    annotated = {int(r["source_frame_index"]): r for r in rows(SPARSE / "frames.csv")
                 if r["video_id"] == VIDEO_ID}
    indices = sorted(annotated)
    if len(indices) != 44 or indices != list(range(0, 1291, 30)):
        raise ValueError("Unexpected CVAT grid for corrected job 16")
    width, height = int(annotated[0]["width"]), int(annotated[0]["height"])
    count = indices[-1] + 1
    if max_frames is not None:
        if not 1 <= max_frames <= count:
            raise ValueError("Invalid --max-frames")
        count = max_frames
    video = ROOT / split["relative_path"]
    if sha256(video).lower() != split["sha256"].lower():
        raise ValueError("Source video SHA-256 differs from frozen split")
    if archive.exists():
        raise FileExistsError(archive)
    archive.parent.mkdir(parents=True, exist_ok=True)
    command = ["ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error", "-i", str(video),
               "-frames:v", str(count), "-fps_mode", "passthrough", "-f", "rawvideo",
               "-pix_fmt", "rgb24", "pipe:1"]
    process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    assert process.stdout is not None and process.stderr is not None
    entries = []
    frame_bytes = width * height * 3
    try:
        with zipfile.ZipFile(archive, "x", compression=zipfile.ZIP_STORED) as out:
            for index in range(count):
                payload = process.stdout.read(frame_bytes)
                if len(payload) != frame_bytes:
                    raise ValueError(f"FFmpeg produced a short frame at {index}: {len(payload)} bytes")
                image = Image.frombytes("RGB", (width, height), payload)
                prior = annotated.get(index)
                if prior is not None:
                    with Image.open(SPARSE / prior["image_path"]) as reference:
                        if reference.size != image.size or ImageChops.difference(
                            reference.convert("RGB"), image
                        ).getbbox():
                            raise ValueError(f"Decoded pixels differ from CVAT source at frame {index}")
                target = (720, 1280) if height > width else (1280, 720)
                encoded = image.resize(target, Image.Resampling.BILINEAR) if image.size != target else image
                buffer = io.BytesIO()
                encoded.save(buffer, "JPEG", quality=80, optimize=False)
                jpeg = buffer.getvalue()
                name = f"frames/{index:04d}.jpg"
                out.writestr(name, jpeg)
                entries.append({"frameKey": f"{VIDEO_ID}:{index}", "width": width,
                                "height": height, "encodedWidth": target[0],
                                "encodedHeight": target[1], "image": name,
                                "sha256": hashlib.sha256(jpeg).hexdigest()})
            out.writestr("frames.json", json.dumps(entries, indent=2))
            out.write(ROOT / "termux_remote_quality.py", "termux_remote_quality.py")
        process.stdout.close()
        stderr = process.stderr.read().decode(errors="replace")
        if process.wait() != 0:
            raise RuntimeError(f"FFmpeg failed: {stderr[-1000:]}")
    except BaseException:
        process.kill()
        process.wait()
        if archive.exists():
            archive.unlink()
        raise
    print(f"Prepared {count} frames: {archive} ({archive.stat().st_size:,} bytes)", flush=True)
    print(f"Model check at replay: {MODEL_ID} {EXPECTED_SHA256}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--max-frames", type=int)
    args = parser.parse_args()
    prepare(args.archive, args.max_frames)
