"""Prepare a compact replay package on the laptop; run it from Termux on VPN.

Preparation needs Pillow. Replay uses only Python's standard library. This is
for detection-quality comparison, not network latency measurement.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import time
import urllib.error
import urllib.request
import zipfile
from pathlib import Path


MODEL_ID = "yolo26n-ppe-v2-960"
EXPECTED_SHA256 = "1d2aa9e26452c7413c279a018f050ef291f42b8d67dd60defc48161dc9a8b540"
CLASSES = ("person", "helmet", "safety_vest", "gloves", "safety_boots")


def prepare(root: Path, archive: Path) -> None:
    from PIL import Image

    with (root / "frames.csv").open(newline="", encoding="utf-8") as handle:
        frames = list(csv.DictReader(handle))
    if not frames:
        raise ValueError("No frames in frames.csv")
    entries = []
    archive.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(archive, "x", compression=zipfile.ZIP_STORED) as out:
        for index, frame in enumerate(frames):
            with Image.open(root / frame["image_path"]) as source:
                if source.size != (int(frame["width"]), int(frame["height"])):
                    raise ValueError(f"Dimension mismatch: {frame['frame_key']}")
                image = source.convert("RGB")
                target = (720, 1280) if image.height > image.width else (1280, 720)
                if image.size != target:
                    image = image.resize(target, Image.Resampling.BILINEAR)
                buffer = io.BytesIO()
                image.save(buffer, "JPEG", quality=80, optimize=False)
                payload = buffer.getvalue()
            name = f"frames/{index:04d}.jpg"
            out.writestr(name, payload)
            entries.append({"frameKey": frame["frame_key"], "width": int(frame["width"]),
                            "height": int(frame["height"]), "encodedWidth": target[0],
                            "encodedHeight": target[1], "image": name,
                            "sha256": hashlib.sha256(payload).hexdigest()})
        out.writestr("frames.json", json.dumps(entries, indent=2))
        out.write(Path(__file__), "termux_remote_quality.py")
    print(f"Prepared {len(entries)} frames: {archive} ({archive.stat().st_size:,} bytes)")


def request_json(url: str, body: bytes | None = None, content_type: str | None = None) -> dict:
    headers = {"Accept": "application/json"}
    if content_type:
        headers["Content-Type"] = content_type
    request = urllib.request.Request(url, data=body, headers=headers,
                                     method="POST" if body is not None else "GET")
    with urllib.request.urlopen(request, timeout=120) as response:
        return json.load(response)


def multipart(metadata: dict, jpeg: bytes) -> tuple[bytes, str]:
    boundary = "ppe-quality-replay-boundary"
    prefix = (f"--{boundary}\r\nContent-Disposition: form-data; name=\"metadata\"\r\n\r\n"
              + json.dumps(metadata, separators=(",", ":"))
              + f"\r\n--{boundary}\r\nContent-Disposition: form-data; name=\"frame\"; "
                "filename=\"frame.jpg\"\r\nContent-Type: image/jpeg\r\n\r\n").encode()
    return prefix + jpeg + f"\r\n--{boundary}--\r\n".encode(), f"multipart/form-data; boundary={boundary}"


def replay(root: Path, server: str, output: Path, max_frames: int | None = None) -> None:
    entries = json.loads((root / "frames.json").read_text(encoding="utf-8"))
    server = server.rstrip("/")
    status = request_json(server + "/v1/status")
    model = status.get("model", {})
    if status.get("status") != "ready" or model.get("modelId") != MODEL_ID:
        raise RuntimeError(f"Wrong remote model/status: {status}")
    if model.get("modelSha256", "").lower() != EXPECTED_SHA256:
        raise RuntimeError("Remote model hash changed; stop and verify deployment")
    if output.exists():
        records = [json.loads(line) for line in output.read_text(encoding="utf-8").splitlines()]
        if not records or records[0].get("model", {}).get("modelSha256") != EXPECTED_SHA256:
            raise RuntimeError("Existing output has a different or missing model manifest")
        completed = {record["frameKey"] for record in records[1:]}
    else:
        output.write_text(json.dumps({"recordType": "manifest", "model": model,
                                      "payload": "720p JPEG80 Pillow bilinear replay surrogate",
                                      "frameCount": len(entries)}) + "\n", encoding="utf-8")
        completed = set()
    if max_frames is not None and max_frames < 1:
        raise ValueError("--max-frames must be positive")
    for index, entry in enumerate(entries[:max_frames]):
        key = entry["frameKey"]
        if key in completed:
            continue
        jpeg = (root / entry["image"]).read_bytes()
        if hashlib.sha256(jpeg).hexdigest() != entry["sha256"]:
            raise RuntimeError(f"Corrupt JPEG: {key}")
        metadata = {"apiVersion": "1.0", "frameId": f"quality_{index:08d}",
                    "sequenceNumber": index, "captureTimestampMs": int(time.time() * 1000),
                    "modelId": MODEL_ID, "selectedClasses": list(CLASSES)}
        body, content_type = multipart(metadata, jpeg)
        try:
            result = request_json(server + "/v1/inference", body, content_type)
        except urllib.error.HTTPError as exc:
            raise RuntimeError(f"HTTP {exc.code} on {key}: {exc.read()[:500]!r}") from exc
        if result.get("frameId") != metadata["frameId"] or result.get("model", {}).get("modelId") != MODEL_ID:
            raise RuntimeError(f"Response identity mismatch: {key}")
        detections = []
        for detection in result["allDetections"]:
            box = detection["boxNormalized"]
            detections.append({"classId": detection["classId"],
                               "className": detection["className"],
                               "confidence": detection["confidence"],
                               "xyxy": [box["x"] * entry["width"], box["y"] * entry["height"],
                                        (box["x"] + box["width"]) * entry["width"],
                                        (box["y"] + box["height"]) * entry["height"]]})
        record = {"recordType": "prediction", "frameKey": key,
                  "frameWidth": entry["width"], "frameHeight": entry["height"],
                  "encodedWidth": entry["encodedWidth"], "encodedHeight": entry["encodedHeight"],
                  "encodedBytes": len(jpeg), "detections": detections}
        with output.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record) + "\n")
        print(f"{index + 1}/{len(entries)} {key}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="action", required=True)
    prep = sub.add_parser("prepare")
    prep.add_argument("--replay-root", type=Path, required=True)
    prep.add_argument("--archive", type=Path, required=True)
    run = sub.add_parser("run")
    run.add_argument("--root", type=Path, default=Path("."))
    run.add_argument("--server", default="http://192.168.2.126:8082")
    run.add_argument("--output", type=Path, default=Path("remote_yolo26n960.jsonl"))
    run.add_argument("--max-frames", type=int, help="process only the first N frames (for a smoke test)")
    args = parser.parse_args()
    if args.action == "prepare":
        prepare(args.replay_root, args.archive)
    else:
        replay(args.root, args.server, args.output, args.max_frames)


if __name__ == "__main__":
    main()
