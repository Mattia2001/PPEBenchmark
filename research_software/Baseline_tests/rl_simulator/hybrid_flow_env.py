"""Optional causal LK overlay for the 30 FPS replay; no GT is used by LK.

The measured Android LK work is represented as an added remote-completion
delay. The Python implementation still runs synchronously for offline replay;
its wall-clock runtime is diagnostic, not substituted for device timing.
"""

from __future__ import annotations

import heapq
import math
import time
from dataclasses import replace

import cv2

from hybrid_quality_env import HybridReplayCore
from incremental_box_flow import IncrementalBoxFlow
from quality_env import LOCAL, REMOTE


class HybridFlowReplayCore(HybridReplayCore):
    def __init__(self, pts_ms, available, decision_indices, local_profile,
                 remote_profile, image_provider, price=.07, seed=0,
                 flow_step_ms=4.02, flow_setup_ms=.85, ring_capacity=48,
                 flow_scale=.5, tracker_factory=None):
        self.image_provider = image_provider
        self.flow_step_ms = float(flow_step_ms)
        self.flow_setup_ms = float(flow_setup_ms)
        self.ring_capacity = ring_capacity
        self.flow_scale = flow_scale
        self.tracker_factory = tracker_factory
        if (not math.isfinite(self.flow_step_ms) or self.flow_step_ms < 0 or
                not math.isfinite(self.flow_setup_ms) or self.flow_setup_ms < 0):
            raise ValueError("Tracker processing costs must be finite/nonnegative")
        super().__init__(pts_ms, available, decision_indices,
                         local_profile, remote_profile, price, seed)
        self.index_by_key = {frame.key: index for index, frame in self.frames.items()}
        self.frame_period_ms = sorted(b-a for a, b in zip(self.pts, self.pts[1:]))[
            (len(self.pts)-1)//2]
        first = self.frames[0]
        self.tracker = self._new_tracker(first)

    def _new_tracker(self, first):
        if self.tracker_factory is not None:
            return self.tracker_factory(first.width, first.height)
        return IncrementalBoxFlow(first.width, first.height,
                                  scale=self.flow_scale, capacity=self.ring_capacity)

    def reset(self, seed=None):
        first = self.frames[0]
        self.tracker = self._new_tracker(first)
        self.flow_diagnostics = {"remote_arrivals": 0, "expired": 0,
                                 "catchup_wall_ms": [], "tick_wall_ms": [],
                                 "charged_delay_ms": [], "static_boxes": 0}
        return super().reset(seed)

    def _camera_tick(self, index):
        gray = self.image_provider(self.frames[index].key)
        self.tracker.push(index, gray)
        if self.tracker.last_step_ms:
            self.flow_diagnostics["tick_wall_ms"].append(self.tracker.last_step_ms)

    def _admit(self, index):
        old_serial = self.serial
        super()._admit(index)
        if self.mode != REMOTE or self.serial == old_serial:
            return
        for offset, (when, serial, source, route, failed) in enumerate(self.events):
            if serial == self.serial:
                if not failed:
                    network_delay = when - self.pts[source]
                    transitions = math.ceil(network_delay / self.frame_period_ms)
                    processing = self.flow_setup_ms + transitions*self.flow_step_ms
                    self.events[offset] = (when + processing, serial, source, route, failed)
                    heapq.heapify(self.events)
                    self.flow_diagnostics["charged_delay_ms"].append(processing)
                break

    def _accept_publication(self, index, route, when):
        if route == LOCAL:
            self.tracker.active = None
            return True
        self.flow_diagnostics["remote_arrivals"] += 1
        begin = time.perf_counter()
        accepted = self.tracker.arrival(index, self.frames[index].remote)
        self.flow_diagnostics["catchup_wall_ms"].append(
            (time.perf_counter()-begin)*1000)
        if not accepted:
            self.flow_diagnostics["expired"] += 1
        return accepted

    def _visible_detections(self):
        raw = super()._visible_detections()
        if self.source is None or self.source[1] != REMOTE:
            return raw
        source_index = self.index_by_key[self.source[0].key]
        if self.tracker.source_index != source_index or self.tracker.active is None:
            self.flow_diagnostics["static_boxes"] += len(raw)
            return raw
        boxes, statuses, _ = self.tracker.boxes()
        self.flow_diagnostics["static_boxes"] += sum(
            state not in ("tracked", "expanded") for state in statuses)
        return boxes

    def _observation_source(self):
        if self.source is None or self.source[1] == LOCAL:
            return self.source
        frame, route, when = self.source
        return replace(frame, remote=self._visible_detections()), route, when


try:
    import gymnasium as gym
    import numpy as np
except ImportError:
    gym = None


if gym is not None:
    class HybridFlowQualityEnv(gym.Env):
        """Gym adapter; actions remain 1 Hz and camera/LK ticks remain ~30 FPS."""
        metadata = {"render_modes": []}

        def __init__(self, episode, local_profile, remote_profile, image_provider,
                     price=.07, seed=0, flow_step_ms=4.02, flow_setup_ms=.85,
                     tracker_factory=None):
            super().__init__()
            self.episode = episode
            self.local_profile, self.remote_profile = local_profile, remote_profile
            self.image_provider = image_provider
            self.price, self.seed_value = price, seed
            self.flow_step_ms, self.flow_setup_ms = flow_step_ms, flow_setup_ms
            self.tracker_factory = tracker_factory
            self.core = self._make_core(episode)
            self.action_space = gym.spaces.Discrete(2)
            self.observation_space = gym.spaces.Box(0.0, 30.0, shape=(22,),
                                                    dtype=np.float32)

        def _make_core(self, episode):
            return HybridFlowReplayCore(episode.pts_ms, episode.available,
                                        episode.decision_indices,
                                        self.local_profile, self.remote_profile,
                                        self.image_provider, self.price,
                                        self.seed_value, self.flow_step_ms,
                                        self.flow_setup_ms,
                                        tracker_factory=self.tracker_factory)

        def reset(self, *, seed=None, options=None):
            super().reset(seed=seed)
            obs, info = self.core.reset(seed)
            return np.asarray(obs, dtype=np.float32), info

        def step(self, action):
            obs, reward, terminated, info = self.core.step(int(action))
            return np.asarray(obs, dtype=np.float32), float(reward), terminated, False, info


    class HybridFlowEpisodePoolEnv(HybridFlowQualityEnv):
        """Rotate train episodes and load/cache each episode's grayscale frames."""

        def __init__(self, episodes, local_profile, remote_profile, image_provider_factory,
                     price=.07, seed=0, flow_step_ms=4.02, flow_setup_ms=.85,
                     trajectory_cache_factory=None):
            self.episodes = tuple(episodes)
            if not self.episodes or len({ep.video_id for ep in self.episodes}) != len(self.episodes):
                raise ValueError("Need nonempty episodes with unique IDs")
            self.image_provider_factory = image_provider_factory
            self.trajectory_cache_factory = trajectory_cache_factory
            self.providers = {}
            self.tracker_factories = {}
            self.next_episode = self.reset_counter = 0
            first = self.episodes[0]
            provider = self._provider(first)
            tracker_factory = self._tracker_factory(first)
            super().__init__(first, local_profile, remote_profile, provider,
                             price, seed, flow_step_ms, flow_setup_ms,
                             tracker_factory)

        def _provider(self, episode):
            if episode.video_id not in self.providers:
                self.providers[episode.video_id] = self.image_provider_factory(episode)
            return self.providers[episode.video_id]

        def _tracker_factory(self, episode):
            if self.trajectory_cache_factory is None:
                return None
            if episode.video_id not in self.tracker_factories:
                self.tracker_factories[episode.video_id] = self.trajectory_cache_factory(
                    episode, self._provider(episode))
            return self.tracker_factories[episode.video_id]

        def reset(self, *, seed=None, options=None):
            if seed is not None:
                self.next_episode = self.reset_counter = 0
            episode = self.episodes[self.next_episode]
            self.next_episode = (self.next_episode + 1) % len(self.episodes)
            episode_seed = seed if seed is not None else self.seed_value + 1009*self.reset_counter
            self.reset_counter += 1
            self.episode = episode
            self.image_provider = self._provider(episode)
            self.tracker_factory = self._tracker_factory(episode)
            self.core = self._make_core(episode)
            obs, info = super().reset(seed=episode_seed)
            return obs, {**info, "video_id": episode.video_id}

