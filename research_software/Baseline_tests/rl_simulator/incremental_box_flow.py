"""Batched incremental LK tracker with a bounded grayscale camera ring.

Python OpenCV 5.1 does not accept the tuple returned by
buildOpticalFlowPyramid as a calcOpticalFlowPyrLK input, although the C++ API
does. This Python pilot stores resized gray images and batches all active box
points into one forward/backward LK pair per camera transition.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import time

import cv2
import numpy as np

from sparse_box_flow import _points, _translate
from quality_env import overlap


MIN_POINTS = 3
LK_ARGS = {"winSize": (15, 15), "maxLevel": 2,
           "criteria": (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 20, .03)}


@dataclass
class BoxPoints:
    detection: dict
    origin: np.ndarray
    current: np.ndarray
    status: str


class IncrementalBoxFlow:
    def __init__(self, width, height, scale=.5, capacity=48,
                 person_fallback=False):
        if capacity < 2 or not 0 < scale <= 1:
            raise ValueError("Invalid ring capacity or image scale")
        self.width, self.height, self.scale = width, height, scale
        self.ring = deque(maxlen=capacity)
        self.person_fallback = person_fallback
        self.active = None
        self.source_index = self.current_index = None
        self.last_step_ms = 0.0

    def push(self, index, gray):
        """Camera tick; process one transition if a remote box set is active."""
        if gray.ndim != 2 or gray.dtype != np.uint8:
            raise ValueError("Expected resized uint8 gray camera image")
        if self.ring and index != self.ring[-1][0] + 1:
            raise ValueError("Camera frames must be contiguous and ordered")
        previous = self.ring[-1][1] if self.ring else None
        self.ring.append((index, gray))
        self.last_step_ms = 0.0
        if self.active is not None and previous is not None:
            begin = time.perf_counter()
            self._advance(previous, gray)
            self.last_step_ms = (time.perf_counter() - begin) * 1000
            self.current_index = index

    def arrival(self, source_index, detections):
        """Activate a response and catch it up through buffered camera frames.

        Returns False if the source frame has expired; no extrapolation from
        an unavailable source image is attempted.
        """
        keys = [i for i, _ in self.ring]
        if source_index not in keys:
            return False
        if self.source_index is not None and source_index <= self.source_index:
            return False  # Never replace a fresher remote result with an older one.
        source_pos = keys.index(source_index)
        source = self.ring[source_pos][1]
        tracks = []
        for det in detections:
            box = tuple(float(x) * self.scale for x in det["xyxy"])
            max_corners = 36 if (det["xyxy"][2] - det["xyxy"][0]) * (
                det["xyxy"][3] - det["xyxy"][1]) > 5000 else 18
            points = _points(source, box, 0, max_corners)
            status = "tracked"
            if points is None or len(points) < MIN_POINTS:
                points = _points(source, box, .15, max_corners)
                status = "expanded"
            if points is None or len(points) < MIN_POINTS:
                points = np.empty((0, 2), dtype=np.float32)
                status = "no_points"
            else:
                points = points.reshape(-1, 2).astype(np.float32)
            tracks.append(BoxPoints(det, points.copy(), points.copy(), status))
        self.active = tracks
        self.source_index = source_index
        self.current_index = source_index
        for (_, previous), (index, current) in zip(
                list(self.ring)[source_pos:], list(self.ring)[source_pos + 1:]):
            self._advance(previous, current)
            self.current_index = index
        return True

    def _advance(self, before, after):
        active = [track for track in self.active if len(track.current) >= MIN_POINTS]
        if not active:
            return
        lengths = [len(track.current) for track in active]
        points = np.concatenate([track.current for track in active]).astype(np.float32)
        forward, status, _ = cv2.calcOpticalFlowPyrLK(
            before, after, points.reshape(-1, 1, 2), None, **LK_ARGS)
        if forward is None or status is None:
            for track in active:
                track.current = track.origin = np.empty((0, 2), dtype=np.float32)
                track.status = "flow_failed"
            return
        backward, reverse_status, _ = cv2.calcOpticalFlowPyrLK(
            after, before, forward, None, **LK_ARGS)
        if backward is None or reverse_status is None:
            for track in active:
                track.current = track.origin = np.empty((0, 2), dtype=np.float32)
                track.status = "backward_failed"
            return
        forward, backward = forward.reshape(-1, 2), backward.reshape(-1, 2)
        keep = (status.reshape(-1) == 1) & (reverse_status.reshape(-1) == 1)
        keep &= np.isfinite(forward).all(axis=1) & np.isfinite(backward).all(axis=1)
        keep &= np.linalg.norm(backward - points, axis=1) <= 1.5
        offset = 0
        for track, length in zip(active, lengths):
            selected = keep[offset:offset + length]
            track.current = forward[offset:offset + length][selected]
            track.origin = track.origin[selected]
            if len(track.current) < MIN_POINTS:
                track.status = "lost_points"
            offset += length

    def boxes(self):
        """Current propagated boxes, statuses and source frame index."""
        if self.active is None:
            return (), (), self.source_index
        motion = {}
        statuses = []
        for i, track in enumerate(self.active):
            displacement = None
            if len(track.current) >= MIN_POINTS:
                vectors = track.current - track.origin
                center = np.median(vectors, axis=0)
                scaled = tuple(float(v) * self.scale for v in track.detection["xyxy"])
                tolerance = max(2.0, .15 * min(scaled[2] - scaled[0],
                                               scaled[3] - scaled[1]))
                inlier = np.linalg.norm(vectors - center, axis=1) <= tolerance
                if int(inlier.sum()) >= MIN_POINTS and inlier.mean() >= .6:
                    center = np.median(vectors[inlier], axis=0) / self.scale
                    displacement = (float(center[0]), float(center[1]))
                else:
                    track.status = "inconsistent"
            if displacement is not None and track.detection["className"] == "person":
                motion[i] = displacement
            statuses.append((displacement, track.status))
        result, final_status = [], []
        for i, track in enumerate(self.active):
            displacement, status = statuses[i]
            if displacement is None and self.person_fallback and track.detection["className"] == "gloves":
                candidates = [(overlap(track.detection["xyxy"], other.detection["xyxy"]), j)
                              for j, other in enumerate(self.active)
                              if other.detection["className"] == "person" and j in motion]
                if candidates:
                    score, parent = max(candidates)
                    if score > 0:
                        displacement, status = motion[parent], "person_fallback"
            dx, dy = displacement if displacement is not None else (0.0, 0.0)
            new_box = _translate(track.detection["xyxy"], dx, dy,
                                 self.width, self.height)
            result.append({**track.detection, "xyxy": new_box})
            final_status.append(status)
        return tuple(result), tuple(final_status), self.source_index
