"""Train-only grayscale cache for repeated causal LK episode replays."""

from __future__ import annotations

import cv2


class EpisodeGrayCache:
    def __init__(self, paths, scale=.5):
        self.paths = paths
        self.scale = scale
        self.episodes = {}

    @property
    def nbytes(self):
        return sum(image.nbytes for images in self.episodes.values()
                   for image in images.values())

    def provider(self, episode):
        if episode.video_id not in self.episodes:
            images = {}
            for frame in episode.available.values():
                image = cv2.imread(str(self.paths[frame.key]), cv2.IMREAD_GRAYSCALE)
                if image is None:
                    raise ValueError(f"Unreadable camera frame: {self.paths[frame.key]}")
                images[frame.key] = cv2.resize(image, None, fx=self.scale,
                                               fy=self.scale,
                                               interpolation=cv2.INTER_AREA)
            self.episodes[episode.video_id] = images
        images = self.episodes[episode.video_id]
        return lambda key: images[key]
