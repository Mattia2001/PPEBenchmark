"""Causal sparse LK translation of a delayed detector's boxes.

No GT is used. A caller supplies only camera images from the detector's source
frame through the current frame. The first pilot estimates translation only;
person scale and Kalman prediction are intentionally deferred.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from quality_env import overlap


@dataclass(frozen=True)
class TrackResult:
    box: tuple[float, float, float, float]
    status: str
    valid_points: int
    displacement: tuple[float, float]


def _points(image, box, margin, max_corners):
    height, width = image.shape
    x1, y1, x2, y2 = box
    dx, dy = (x2 - x1) * margin, (y2 - y1) * margin
    lo_x, lo_y = max(0, int(np.floor(x1 - dx))), max(0, int(np.floor(y1 - dy)))
    hi_x, hi_y = min(width, int(np.ceil(x2 + dx))), min(height, int(np.ceil(y2 + dy)))
    if hi_x - lo_x < 3 or hi_y - lo_y < 3:
        return None
    mask = np.zeros((height, width), dtype=np.uint8)
    mask[lo_y:hi_y, lo_x:hi_x] = 255
    return cv2.goodFeaturesToTrack(image, maxCorners=max_corners,
                                   qualityLevel=.01, minDistance=2, mask=mask,
                                   blockSize=3)


def _flow(gray_frames, box, scale, min_points=3):
    """Track source points through all intervening captured frames."""
    scaled = tuple(float(v) * scale for v in box)
    max_corners = 36 if (box[2] - box[0]) * (box[3] - box[1]) > 5000 else 18
    initial = _points(gray_frames[0], scaled, 0, max_corners)
    expanded = False
    if initial is None or len(initial) < min_points:
        initial = _points(gray_frames[0], scaled, .15, max_corners)
        expanded = True
    if initial is None or len(initial) < min_points:
        return None, 0, "no_points"
    origin = initial.reshape(-1, 2).astype(np.float32)
    current = origin.copy()
    lk = {"winSize": (15, 15), "maxLevel": 2,
          "criteria": (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 20, .03)}
    for previous_image, next_image in zip(gray_frames, gray_frames[1:]):
        if len(current) < min_points:
            return None, len(current), "lost_points"
        forward, status, _ = cv2.calcOpticalFlowPyrLK(
            previous_image, next_image, current.reshape(-1, 1, 2), None, **lk)
        if forward is None or status is None:
            return None, 0, "flow_failed"
        backward, back_status, _ = cv2.calcOpticalFlowPyrLK(
            next_image, previous_image, forward, None, **lk)
        if backward is None or back_status is None:
            return None, 0, "backward_failed"
        forward, backward = forward.reshape(-1, 2), backward.reshape(-1, 2)
        keep = (status.reshape(-1) == 1) & (back_status.reshape(-1) == 1)
        keep &= np.isfinite(forward).all(axis=1) & np.isfinite(backward).all(axis=1)
        keep &= np.linalg.norm(backward - current, axis=1) <= 1.5
        current, origin = forward[keep], origin[keep]
    if len(current) < min_points:
        return None, len(current), "lost_points"
    vectors = current - origin
    center = np.median(vectors, axis=0)
    residual = np.linalg.norm(vectors - center, axis=1)
    # Reject a set of points that is internally inconsistent, not merely
    # individual outliers. Coherent background motion is still a limitation.
    tolerance = max(2.0, .15 * min(scaled[2] - scaled[0], scaled[3] - scaled[1]))
    inlier = residual <= tolerance
    if int(inlier.sum()) < min_points or inlier.mean() < .6:
        return None, int(inlier.sum()), "inconsistent"
    center = np.median(vectors[inlier], axis=0) / scale
    return (float(center[0]), float(center[1])), int(inlier.sum()), (
        "expanded" if expanded else "tracked")


def _translate(box, dx, dy, width, height):
    x1, y1, x2, y2 = map(float, box)
    # Preserve the box's size where possible; clip if it reaches the image.
    x1, x2 = x1 + dx, x2 + dx
    y1, y2 = y1 + dy, y2 + dy
    if x1 < 0: x2 -= x1; x1 = 0
    if y1 < 0: y2 -= y1; y1 = 0
    if x2 > width: x1 -= x2 - width; x2 = width
    if y2 > height: y1 -= y2 - height; y2 = height
    return (max(0.0, x1), max(0.0, y1), min(float(width), x2), min(float(height), y2))


def propagate(detections, gray_frames, width, height, scale=.5,
              person_fallback=False):
    """Return transformed detections and per-box tracking diagnostics.

    Gloves with fewer than three trustworthy LK points may inherit an
    overlapping person's measured translation only in the fallback ablation.
    All other failed boxes remain static. Confidence/classes are unchanged.
    """
    if not gray_frames or any(im.ndim != 2 for im in gray_frames):
        raise ValueError("Need source-to-current grayscale camera frames")
    if len(gray_frames) == 1:
        return tuple(detections), tuple(TrackResult(tuple(d["xyxy"]), "same_frame", 0, (0, 0))
                                        for d in detections)
    person_motion = {}
    raw = []
    for i, det in enumerate(detections):
        displacement, count, status = _flow(gray_frames, det["xyxy"], scale)
        raw.append((displacement, count, status))
        if det["className"] == "person" and displacement is not None:
            person_motion[i] = displacement
    transformed, diagnostics = [], []
    for i, det in enumerate(detections):
        displacement, count, status = raw[i]
        if displacement is None and person_fallback and det["className"] == "gloves":
            candidates = [(overlap(det["xyxy"], parent["xyxy"]), j)
                          for j, parent in enumerate(detections)
                          if parent["className"] == "person" and j in person_motion]
            if candidates:
                score, parent_index = max(candidates)
                if score > 0:
                    displacement = person_motion[parent_index]
                    status = "person_fallback"
        dx, dy = displacement if displacement is not None else (0.0, 0.0)
        new_box = _translate(det["xyxy"], dx, dy, width, height)
        transformed.append({**det, "xyxy": new_box})
        diagnostics.append(TrackResult(new_box, status, count, (dx, dy)))
    return tuple(transformed), tuple(diagnostics)
