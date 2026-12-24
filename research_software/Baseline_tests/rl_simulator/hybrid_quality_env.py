"""Gymnasium environment with ~1 Hz decisions and ~30 FPS event-time replay.

The reward keeps the pilot's macro-F1@IoU0.5 minus a remote price, but scores
the *visible* boxes against the next annotated camera frame. No reward is
created for unannotated intermediate frames. This module does not train a
policy and does not read validation or test files by itself.
"""

from __future__ import annotations

import heapq
import math
import random
from dataclasses import dataclass

from quality_env import LOCAL, REMOTE, observation, quality


@dataclass(frozen=True)
class HybridEpisode:
    video_id: str
    pts_ms: tuple[float, ...]
    available: dict
    decision_indices: tuple[int, ...]


class HybridReplayCore:
    """One in-flight job per backend, latest-camera-frame admission, no queue.

    `pts_ms` contains every camera frame. `available` maps source indices to
    paired LOCAL/REMOTE predictions; it may be sparse until dense train replays
    are collected. `decision_indices` are the frames with ground truth, at
    approximately 1 Hz, including source frame zero.

    The first interval is forced LOCAL. At each subsequent decision, the
    chosen mode remains fixed until the next annotated frame. The action's
    reward is evaluated at that *next* frame, so it is causally assigned to
    the interval controlled by the action.
    """

    def __init__(self, pts_ms, available, decision_indices, local_profile,
                 remote_profile, price=0.07, seed=0):
        self.pts = tuple(float(value) for value in pts_ms)
        self.frames = dict(available)
        self.decisions = tuple(decision_indices)
        self.profiles = (local_profile, remote_profile)
        self.price = float(price)
        self.rng = random.Random(seed)
        if (len(self.pts) < 3 or any(not math.isfinite(x) for x in self.pts) or
                any(b <= a for a, b in zip(self.pts, self.pts[1:]))):
            raise ValueError("Camera PTS must be finite and strictly increasing")
        if (len(self.decisions) < 3 or self.decisions[0] != 0 or
                tuple(sorted(set(self.decisions))) != self.decisions or
                self.decisions[-1] >= len(self.pts)):
            raise ValueError("Need ordered, unique annotated decisions including frame zero")
        if not math.isfinite(self.price) or self.price < 0:
            raise ValueError("Remote interval price must be finite and nonnegative")
        if not set(self.decisions).issubset(self.frames):
            raise ValueError("Every decision frame needs an image replay and ground truth")
        for index, frame in self.frames.items():
            if (index < 0 or index >= len(self.pts) or
                    abs(frame.time_ms - self.pts[index]) > .6):
                raise ValueError(f"Frame/PTS mismatch: {frame.key}")
            if (frame.width != self.frames[0].width or
                    frame.height != self.frames[0].height):
                raise ValueError("All boxes must use the same upright image coordinates")

    def reset(self, seed=None):
        if seed is not None:
            self.rng.seed(seed)
        self.position = 1  # First agent decision is the second annotated frame.
        self.mode = self.last_action = LOCAL
        self.previous_decision_ms = None
        self.pending_remote = self.awaiting_remote = False
        self.busy = {LOCAL: False, REMOTE: False}
        self.events, self.serial = [], 0
        self.visible_index, self.source = -1, None
        self.trace = []
        self.admitted = {LOCAL: 0, REMOTE: 0}
        self.published = {LOCAL: 0, REMOTE: 0}
        self.discarded_stale = self.discarded_mode = self.failed = 0
        first_decision = self.decisions[1]
        for index in range(first_decision + 1):
            self._finish(self.pts[index])
            self._camera_tick(index)
            if index < first_decision:
                self._admit(index)
        return self._observe(), {"forced_first_action": "LOCAL",
                                 "decision_frame_key": self.frames[first_decision].key}

    def _finish(self, until_ms):
        while self.events and self.events[0][0] <= until_ms:
            when, _, index, route, failed = heapq.heappop(self.events)
            self.busy[route] = False
            if route == REMOTE:
                self.pending_remote = False
            if failed:
                outcome = "failed"
                self.failed += 1
            elif index <= self.visible_index:
                outcome = "stale"
                self.discarded_stale += 1
            elif route != self.mode and not (self.awaiting_remote and route == LOCAL):
                outcome = "mode_mismatch"
                self.discarded_mode += 1
            elif not self._accept_publication(index, route, when):
                outcome = "tracker_expired"
            else:
                outcome = "published"
                self.visible_index = index
                self.source = (self.frames[index], route, when)
                self.published[route] += 1
                if route == REMOTE:
                    self.awaiting_remote = False
            self.trace.append((when, outcome, self.frames[index].key, route))

    def _accept_publication(self, index, route, when):
        return True

    def _admit(self, index):
        if index not in self.frames or self.busy[self.mode]:
            return
        delay, failed = self.profiles[self.mode].draw(self.rng)
        if not math.isfinite(delay) or delay < 0:
            raise ValueError("Profile returned an invalid latency")
        self.serial += 1
        now = self.pts[index]
        heapq.heappush(self.events, (now + delay, self.serial, index, self.mode, failed))
        self.busy[self.mode] = True
        self.admitted[self.mode] += 1
        if self.mode == REMOTE:
            self.pending_remote = True
        self.trace.append((now, "request", self.frames[index].key, self.mode))

    def _camera_tick(self, index):
        """Optional causal camera processing hook (no-op without a tracker)."""

    def _visible_detections(self):
        if self.source is None:
            return ()
        frame, route, _ = self.source
        return frame.local if route == LOCAL else frame.remote

    def _observation_source(self):
        return self.source

    def _observe(self):
        index = self.decisions[self.position]
        return observation(self.frames[index], self._observation_source(), self.pts[index],
                           self.mode, self.pending_remote, self.last_action,
                           self.previous_decision_ms)

    def step(self, action):
        if action not in (LOCAL, REMOTE):
            raise ValueError(action)
        if self.position >= len(self.decisions) - 1:
            raise RuntimeError("Episode finished; the last annotated frame is for scoring")
        current = self.decisions[self.position]
        following = self.decisions[self.position + 1]
        previous_mode = self.mode
        self.mode = self.last_action = action
        if action != previous_mode:
            self.awaiting_remote = action == REMOTE
        self.previous_decision_ms = self.pts[current]
        before_admitted = dict(self.admitted)
        self._admit(current)
        for index in range(current + 1, following + 1):
            self._finish(self.pts[index])
            self._camera_tick(index)
            if index < following:
                self._admit(index)
        target = self.frames[following]
        visible = self._visible_detections()
        overlay_quality = quality(target.truth, visible) if self.source is not None else 0.0
        cost = self.price if action == REMOTE else 0.0
        reward = overlay_quality - cost
        self.position += 1
        terminated = self.position == len(self.decisions) - 1
        obs = [0.0] * 22 if terminated else self._observe()
        info = {
            "decision_frame_key": self.frames[current].key,
            "evaluation_frame_key": target.key,
            "mode": "REMOTE" if action == REMOTE else "LOCAL",
            "visible_source_key": self.source[0].key if self.source else None,
            "visible_source_route": ("REMOTE" if self.source[1] == REMOTE else "LOCAL")
                                    if self.source else None,
            "visible_source_age_ms": (self.pts[following] - self.source[0].time_ms)
                                     if self.source else None,
            "visible_macro_f1": overlay_quality,
            "remote_interval_price": cost,
            "admitted_local_in_interval": self.admitted[LOCAL] - before_admitted[LOCAL],
            "admitted_remote_in_interval": self.admitted[REMOTE] - before_admitted[REMOTE],
        }
        return obs, reward, terminated, info


try:
    import gymnasium as gym
    import numpy as np
except ImportError:
    gym = None


if gym is not None:
    class HybridQualityEnv(gym.Env):
        """Gymnasium adapter; reward remains raw for validation."""
        metadata = {"render_modes": []}

        def __init__(self, pts_ms, available, decision_indices, local_profile,
                     remote_profile, price=0.07, seed=0):
            super().__init__()
            self.core = HybridReplayCore(pts_ms, available, decision_indices,
                                         local_profile, remote_profile, price, seed)
            self.action_space = gym.spaces.Discrete(2)
            self.observation_space = gym.spaces.Box(0.0, 30.0, shape=(22,), dtype=np.float32)

        def reset(self, *, seed=None, options=None):
            super().reset(seed=seed)
            obs, info = self.core.reset(seed)
            return np.asarray(obs, dtype=np.float32), info

        def step(self, action):
            obs, reward, terminated, info = self.core.step(int(action))
            return np.asarray(obs, dtype=np.float32), float(reward), terminated, False, info


    class HybridEpisodePoolEnv(HybridQualityEnv):
        """Cycle whole train-video episodes; recurrent state resets at boundaries."""

        def __init__(self, episodes, local_profile, remote_profile, price=0.07, seed=0):
            self.episodes = tuple(episodes)
            if not self.episodes or len({ep.video_id for ep in self.episodes}) != len(self.episodes):
                raise ValueError("Need nonempty episodes with unique video IDs")
            self.local_profile, self.remote_profile = local_profile, remote_profile
            self.price, self.seed_value = price, seed
            self.next_episode = self.reset_counter = 0
            first = self.episodes[0]
            super().__init__(first.pts_ms, first.available, first.decision_indices,
                             local_profile, remote_profile, price, seed)

        def reset(self, *, seed=None, options=None):
            if seed is not None:
                self.next_episode = self.reset_counter = 0
            spec = self.episodes[self.next_episode]
            self.next_episode = (self.next_episode + 1) % len(self.episodes)
            episode_seed = seed if seed is not None else self.seed_value + 1009 * self.reset_counter
            self.reset_counter += 1
            self.core = HybridReplayCore(spec.pts_ms, spec.available,
                                         spec.decision_indices, self.local_profile,
                                         self.remote_profile, self.price, self.seed_value)
            obs, info = super().reset(seed=episode_seed)
            return obs, {**info, "video_id": spec.video_id}
