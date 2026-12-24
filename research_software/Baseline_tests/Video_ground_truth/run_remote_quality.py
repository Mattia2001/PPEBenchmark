"""Replay canonical frames against the deployed YOLO26n-960 API (not run by import).

Run this on the GPU host over loopback or on a VPN client. The chosen endpoint
changes transport timing, not the images or detection comparison. Requires
Pillow and httpx. Output is append-only JSONL with one record per source frame.
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import time
from pathlib import Path

import httpx
from PIL import Image


CLASSES = ("person", "helmet", "safety_vest", "gloves", "safety_boots")
MODEL_ID = "yolo26n-ppe-v2-960"


def encode_720p_jpeg80(path: Path) -> tuple[bytes, int, int]:
    with Image.open(path) as source:
        image = source.convert("RGB")
        # CameraX 720p is 1280x720 in landscape, 720x1280 when upright.
        target = (720, 1280) if image.height > image.width else (1280, 720)
        if image.size != target:
            image = image.resize(target, Image.Resampling.BILINEAR)
        buffer = io.BytesIO()
        image.save(buffer, "JPEG", quality=80, optimize=False)
        return buffer.getvalue(), *target


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--replay-root", type=Path, required=True)
    parser.add_argument("--server", required=True, help="e.g. http://127.0.0.1:8082 on GPU host")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--max-frames", type=int)
    parser.add_argument("--expected-sha256", help="optional deployed model hash from /v1/status")
    args = parser.parse_args()
    root = args.replay_root.resolve()
    with (root / "frames.csv").open(newline="", encoding="utf-8") as handle:
        frames = list(csv.DictReader(handle))
    if not frames:
        raise ValueError("Empty frames.csv")
    if args.max_frames is not None:
        if args.max_frames < 1:
            raise ValueError("--max-frames must be positive")
        frames = frames[: args.max_frames]
    if args.output.exists():
        raise FileExistsError(args.output)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    server = args.server.rstrip("/")
    with httpx.Client(timeout=60.0, limits=httpx.Limits(max_connections=1)) as client:
        status_response = client.get(f"{server}/v1/status")
        status_response.raise_for_status()
        status = status_response.json()
        model = status["model"]
        if status["status"] != "ready" or model["modelId"] != MODEL_ID:
            raise RuntimeError(f"Unexpected remote model: {status}")
        if args.expected_sha256 and model["modelSha256"].lower() != args.expected_sha256.lower():
            raise RuntimeError("Remote artifact SHA-256 does not match expected value")
        with args.output.open("x", encoding="utf-8") as out:
            out.write(json.dumps({"recordType": "manifest", "model": model,
                                  "payload": "720p JPEG80 Pillow bilinear replay surrogate",
                                  "frameCount": len(frames)}) + "\n")
            for index, frame in enumerate(frames):
                key = frame["frame_key"]
                image_path = root / frame["image_path"]
                payload, width, height = encode_720p_jpeg80(image_path)
                metadata = {"apiVersion": "1.0", "frameId": f"quality_{index:08d}",
                            "sequenceNumber": index, "captureTimestampMs": int(time.time() * 1000),
                            "modelId": MODEL_ID, "selectedClasses": list(CLASSES)}
                response = client.post(f"{server}/v1/inference",
                                       files={"frame": ("frame.jpg", payload, "image/jpeg")},
                                       data={"metadata": json.dumps(metadata)})
                response.raise_for_status()
                result = response.json()
                if result["frameId"] != metadata["frameId"] or result["model"]["modelId"] != MODEL_ID:
                    raise RuntimeError(f"Response identity mismatch: {key}")
                detections = []
                for detection in result["allDetections"]:
                    box = detection["boxNormalized"]
                    detections.append({"classId": detection["classId"],
                                       "className": detection["className"],
                                       "confidence": detection["confidence"],
                                       "xyxy": [box["x"] * int(frame["width"]),
                                                box["y"] * int(frame["height"]),
                                                (box["x"] + box["width"]) * int(frame["width"]),
                                                (box["y"] + box["height"]) * int(frame["height"])]})
                out.write(json.dumps({"recordType": "prediction", "frameKey": key,
                                      "frameWidth": int(frame["width"]),
                                      "frameHeight": int(frame["height"]),
                                      "encodedWidth": width, "encodedHeight": height,
                                      "encodedBytes": len(payload), "detections": detections}) + "\n")
                out.flush()
                if (index + 1) % 20 == 0:
                    print(f"{index + 1}/{len(frames)}")


if __name__ == "__main__":
    main()
