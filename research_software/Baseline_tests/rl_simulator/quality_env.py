"""Event-time quality replay. No model inference and no access to test videos.

Core replay uses the Python standard library so its causality tests run before
Gymnasium is installed. `QualityRoutingEnv` is the Gymnasium adapter.
"""

from __future__ import annotations

import csv
import heapq
import json
import random
import zipfile
from dataclasses import dataclass
from pathlib import Path

CLASSES = ("person", "helmet", "safety_vest", "gloves")
LOCAL, REMOTE = 0, 1


def overlap(a, b):
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    union = (a[2]-a[0])*(a[3]-a[1]) + (b[2]-b[0])*(b[3]-b[1]) - inter
    return inter / union if union > 0 else 0.0


def quality(truth, detections):
    """Macro-F1 at IoU 0.5. Correct absence scores 1; false-only scores 0."""
    values = []
    for name in CLASSES:
        gt = [x["box"] for x in truth if x["label"] == name]
        pred = sorted((x for x in detections if x["className"] == name),
                      key=lambda x: x["confidence"], reverse=True)
        used, tp = set(), 0
        for item in pred:
            candidates = [(overlap(item["xyxy"], box), i)
                          for i, box in enumerate(gt) if i not in used]
            best = max(candidates, default=(0.0, -1))
            if best[0] >= 0.5:
                used.add(best[1]); tp += 1
        fp, fn = len(pred) - tp, len(gt) - tp
        values.append(2*tp/(2*tp+fp+fn) if gt or pred else 1.0)
    return sum(values)/len(values)


@dataclass(frozen=True)
class Frame:
    key: str
    time_ms: float
    width: int
    height: int
    truth: tuple
    local: tuple
    remote: tuple


def load_frames(root: Path, video_id: str, local_file: str, remote_file: str):
    """Validate full aligned replay before selecting one episode/video."""
    root = Path(root)
    rows = list(csv.DictReader((root / "frames.csv").open(encoding="utf-8")))
    boxes = list(csv.DictReader((root / "ground_truth_boxes.csv").open(encoding="utf-8")))
    def predictions(filename):
        records = [json.loads(s) for s in (root / filename).read_text(encoding="utf-8").splitlines()]
        assert records[0]["recordType"] == "manifest"
        data = records[1:]
        assert len(data) == len(rows) == records[0]["frameCount"]
        assert [x["frameKey"] for x in data] == [r["frame_key"] for r in rows]
        return data
    local, remote = predictions(local_file), predictions(remote_file)
    truth_by_key = {}
    for box in boxes:
        truth_by_key.setdefault(box["frame_key"], []).append({
            "label": box["label"],
            "box": tuple(float(box[k]) for k in ("xtl", "ytl", "xbr", "ybr"))})
    selected = []
    for row, lp, rp in zip(rows, local, remote):
        if row["video_id"] != video_id:
            continue
        assert (lp["frameWidth"], lp["frameHeight"]) == (int(row["width"]), int(row["height"]))
        assert (rp["frameWidth"], rp["frameHeight"]) == (int(row["width"]), int(row["height"]))
        selected.append(Frame(row["frame_key"], float(row["pts_seconds"])*1000,
                              int(row["width"]), int(row["height"]),
                              tuple(truth_by_key.get(row["frame_key"], ())),
                              tuple(lp["detections"]), tuple(rp["detections"])))
    if len(selected) < 2:
        raise ValueError(f"Missing/too short video: {video_id}")
    if any(b.time_ms <= a.time_ms for a, b in zip(selected, selected[1:])):
        raise ValueError("Non-increasing source timestamps")
    return selected


@dataclass(frozen=True)
class Profile:
    success_ms: tuple[float, ...]
    failure_ms: tuple[float, ...]
    failure_probability: float

    def draw(self, rng):
        fail = rng.random() < self.failure_probability
        pool = self.failure_ms if fail and self.failure_ms else self.success_ms
        return rng.choice(pool), fail


def load_profile(archive: Path, expected_segment: str, expected_backend: str | None = None):
    """Use whole measured E2E durations, not sums of independently sampled stages."""
    with zipfile.ZipFile(archive) as z:
        name = next(n for n in z.namelist() if n.endswith("frames_table.csv"))
        import io
        rows = list(csv.DictReader(io.StringIO(z.read(name).decode("utf-8-sig"))))
    rows = [r for r in rows if r["segment"] == expected_segment and
            (expected_backend is None or r["configuredBackend"] == expected_backend)]
    good, bad = [], []
    for r in rows:
        if r["outcome"] == "SUCCESS" and r["e2ePublicationMs"]:
            good.append(float(r["e2ePublicationMs"]))
        elif r["attemptDurationMs"]:
            bad.append(float(r["attemptDurationMs"]))
    if not good:
        raise ValueError(f"No measured successful samples: {archive}")
    return Profile(tuple(good), tuple(bad), len(bad)/(len(good)+len(bad)))


def observation(frame, source, now_ms, mode, pending, last_action, previous_decision_ms,
                dwell_remaining_ms=None):
    """Pilot fixed vector; only published detections, never current-frame predictions."""
    values = [float(source is not None), float(mode == REMOTE), float(pending),
              float(last_action == REMOTE),
              min((now_ms-previous_decision_ms)/1000, 10) if previous_decision_ms is not None else 0.0]
    if source is None:
        values += [0.0]*17
        return values if dwell_remaining_ms is None else values + [dwell_remaining_ms / 1000.0]
    old, segment, published_ms = source
    people = [d for d in old.local if d["className"] == "person"] if segment == LOCAL else [d for d in old.remote if d["className"] == "person"]
    detections = old.local if segment == LOCAL else old.remote
    person = max(people, key=lambda d: (d["xyxy"][2]-d["xyxy"][0])*(d["xyxy"][3]-d["xyxy"][1]), default=None)
    area = ((person["xyxy"][2]-person["xyxy"][0])*(person["xyxy"][3]-person["xyxy"][1])/(old.width*old.height)) if person else 0.0
    values += [min((now_ms-old.time_ms)/1000, 30), min((now_ms-published_ms)/1000, 30),
               float(segment == REMOTE), min(len(people), 3)/3, area]
    for name in ("helmet", "safety_vest", "gloves"):
        associated = [d for d in detections if d["className"] == name and person and
                      overlap(d["xyxy"], person["xyxy"]) > 0]
        maximum = max((d["confidence"] for d in associated), default=0.0)
        min_area = min(((d["xyxy"][2]-d["xyxy"][0])*(d["xyxy"][3]-d["xyxy"][1])/(old.width*old.height)
                        for d in associated), default=0.0)
        values += [min(len(associated), 2)/2, maximum, min_area, float(bool(associated))]
    assert len(values) == 22
    return values if dwell_remaining_ms is None else values + [dwell_remaining_ms / 1000.0]


class ReplayCore:
    """One decision per annotated sample; event queue can finish between samples."""
    def __init__(self, frames, local_profile, remote_profile, price=0.05, seed=0,
                 min_dwell_ms=0, dwell_feature=None):
        self.frames, self.profiles = frames, (local_profile, remote_profile)
        self.price, self.rng = price, random.Random(seed)
        if price < 0: raise ValueError("price must be nonnegative")
        if min_dwell_ms < 0: raise ValueError("min_dwell_ms must be nonnegative")
        self.min_dwell_ms = min_dwell_ms
        self.dwell_feature = bool(min_dwell_ms) if dwell_feature is None else bool(dwell_feature)

    def reset(self, seed=None):
        if seed is not None: self.rng.seed(seed)
        self.now = self.frames[0].time_ms
        self.index, self.mode, self.pending = 1, LOCAL, False
        self.last_action, self.previous_decision = LOCAL, None
        self.last_transition_ms = None  # The forced initial LOCAL result does not start a lock.
        self.remote_failure_since_switch = False
        self.source, self.last_published_index = None, -1
        self.events, self.serial, self.trace = [], 0, []
        self._schedule(0, LOCAL, forced=True)  # Local-first is a controller rule, not an agent action.
        self._advance(self.frames[1].time_ms)
        return self._observe()

    def _schedule(self, index, route, forced=False):
        delay, fail = self.profiles[route].draw(self.rng)
        if route == REMOTE: self.pending = True
        self.serial += 1
        heapq.heappush(self.events, (self.now+delay, self.serial, index, route, fail, forced))
        self.trace.append((self.now, "request", self.frames[index].key, route, delay, fail))

    def _advance(self, target):
        reward = 0.0
        while self.events and self.events[0][0] <= target:
            when, _, index, route, fail, forced = heapq.heappop(self.events)
            self.now = when
            if route == REMOTE:
                self.pending = False
                if fail: self.remote_failure_since_switch = True
            frame = self.frames[index]
            # A late reply is logged but cannot rewind the visible source.
            publish = not fail and index > self.last_published_index and route == self.mode
            if publish:
                self.source = (frame, route, when)
                self.last_published_index = index
            q = quality(frame.truth, frame.local if route == LOCAL else frame.remote) if publish else 0.0
            if not forced: reward += q - (self.price if route == REMOTE else 0)
            self.trace.append((when, "published" if publish else "failed_or_discarded", frame.key, route, q, fail))
        self.now = target
        return reward

    def _observe(self):
        remaining = (0.0 if self.last_transition_ms is None else
                     max(0.0, self.min_dwell_ms - (self.now - self.last_transition_ms)))
        return observation(self.frames[self.index], self.source, self.now, self.mode,
                           self.pending, self.last_action, self.previous_decision,
                           remaining if self.dwell_feature else None)

    def step(self, action):
        if action not in (LOCAL, REMOTE): raise ValueError(action)
        if self.index >= len(self.frames): raise RuntimeError("Episode finished")
        frame = self.frames[self.index]
        assert self.now == frame.time_ms
        remaining = (0.0 if self.last_transition_ms is None else
                     max(0.0, self.min_dwell_ms - (self.now - self.last_transition_ms)))
        blocked = (action != self.mode and remaining > 0 and
                   not (self.mode == REMOTE and action == LOCAL and
                        self.remote_failure_since_switch))
        effective = self.mode if blocked else action
        if effective != self.mode:
            self.last_transition_ms = self.now
            self.remote_failure_since_switch = False
        self.previous_decision = self.now
        self.last_action = effective
        if effective == LOCAL:
            self.mode = LOCAL
            self._schedule(self.index, LOCAL)
            executed = "LOCAL"
        else:
            self.mode = REMOTE
            if self.pending:
                executed = "HOLD_REMOTE"  # No duplicate request or extra remote price.
            else:
                self._schedule(self.index, REMOTE)
                executed = "REMOTE"
        self.index += 1
        done = self.index >= len(self.frames)
        target = max((event[0] for event in self.events), default=self.now) if done else self.frames[self.index].time_ms
        reward = self._advance(target)
        obs = [0.0]*(23 if self.dwell_feature else 22) if done else self._observe()
        return obs, reward, done, {"executed": executed, "now_ms": self.now,
                                   "published_index": self.last_published_index,
                                   "requested_action": action, "effective_action": effective,
                                   "dwell_blocked": blocked, "dwell_remaining_ms_before": remaining}


try:
    import gymnasium as gym
    import numpy as np
except ImportError:
    gym = None


if gym is not None:
    class QualityRoutingEnv(gym.Env):
        """Gymnasium adapter; no training should start before pilot limitations are reviewed."""
        metadata = {"render_modes": []}
        def __init__(self, frames, local_profile, remote_profile, price=0.05, seed=0,
                     min_dwell_ms=0, dwell_feature=None):
            super().__init__()
            self.core = ReplayCore(frames, local_profile, remote_profile, price, seed,
                                   min_dwell_ms=min_dwell_ms,
                                   dwell_feature=dwell_feature)
            self.action_space = gym.spaces.Discrete(2)
            self.observation_space = gym.spaces.Box(0.0, 30.0,
                                                    shape=(23 if self.core.dwell_feature else 22,),
                                                    dtype=np.float32)

        def reset(self, *, seed=None, options=None):
            super().reset(seed=seed)
            return np.asarray(self.core.reset(seed), dtype=np.float32), {"forced_first_action": "LOCAL"}

        def step(self, action):
            obs, reward, done, info = self.core.step(int(action))
            return np.asarray(obs, dtype=np.float32), float(reward), done, False, info
