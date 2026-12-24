"""Offline-only memoization of causal LK trajectories for repeated replays.

The camera/arrival scheduler and its modeled device latency are unchanged.
Only Python wall-clock optical-flow calculations already made for an episode
and remote source frame are reused. No ground truth enters this cache.
"""

from collections import deque

from incremental_box_flow import IncrementalBoxFlow


class TrajectoryCache:
    def __init__(self, episode, image_provider, scale=.5, capacity=48):
        self.episode = episode
        self.image_provider = image_provider
        self.scale = scale
        self.capacity = capacity
        self.trajectories = {}
        self.hits = 0
        self.calculated = 0

    def factory(self, width, height):
        return MemoizedBoxFlow(self, width, height)

    def result(self, source, target, width, height):
        if source not in self.trajectories:
            tracker = IncrementalBoxFlow(width, height, scale=self.scale,
                                         capacity=self.capacity)
            tracker.push(source, self.image_provider(self.episode.available[source].key))
            tracker.arrival(source, self.episode.available[source].remote)
            self.trajectories[source] = (tracker, [tracker.boxes()])
            self.calculated += 1
        tracker, results = self.trajectories[source]
        while source + len(results) <= target:
            index = source + len(results)
            tracker.push(index, self.image_provider(self.episode.available[index].key))
            results.append(tracker.boxes())
            self.calculated += 1
        self.hits += 1
        return results[target-source]

    @property
    def estimated_bytes(self):
        # A conservative serialized-box accounting, excluding decoded gray images.
        return sum(len(str(item)) for _, results in self.trajectories.values()
                   for item in results)


class MemoizedBoxFlow:
    def __init__(self, cache, width, height):
        self.cache = cache
        self.width, self.height = width, height
        self.ring = deque(maxlen=cache.capacity)
        self.active = None
        self.source_index = None
        self.current_index = None
        self.last_step_ms = 0.0

    def push(self, index, gray):
        if self.ring and index != self.ring[-1] + 1:
            raise ValueError("Camera frames must be contiguous and ordered")
        self.ring.append(index)
        self.current_index = index
        self.last_step_ms = 0.0
        if self.active is not None:
            self.cache.result(self.source_index, index, self.width, self.height)

    def arrival(self, source_index, detections):
        if source_index not in self.ring:
            return False
        if self.source_index is not None and source_index <= self.source_index:
            return False
        expected = self.cache.episode.available[source_index].remote
        if detections != expected:
            raise ValueError("Memoized LK requires the episode's fixed remote detections")
        self.source_index = source_index
        self.active = True
        self.cache.result(source_index, self.current_index, self.width, self.height)
        return True

    def boxes(self):
        if self.active is None:
            return (), (), self.source_index
        return self.cache.result(self.source_index, self.current_index,
                                 self.width, self.height)
