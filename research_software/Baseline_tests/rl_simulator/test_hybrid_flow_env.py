"""Causal camera/GT, tracking, device-cost and ring-expiry checks."""

import unittest

import cv2
import numpy as np
from gymnasium.utils.env_checker import check_env

from hybrid_flow_env import (HybridFlowEpisodePoolEnv, HybridFlowQualityEnv,
                             HybridFlowReplayCore)
from hybrid_quality_env import HybridEpisode
from quality_env import Frame, Profile, REMOTE


class HybridFlowTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(44)
        source = np.zeros((100, 100), dtype=np.uint8)
        source[20:50, 20:50] = rng.integers(0, 256, (30, 30), dtype=np.uint8)
        self.images = [cv2.warpAffine(source, np.float32([[1, 0, 2*i], [0, 1, i]]),
                                      (100, 100)) for i in range(7)]
        self.pts = tuple(100*i for i in range(7))
        self.frames = {}
        for i, t in enumerate(self.pts):
            box = (20+2*i, 20+i, 50+2*i, 50+i)
            det = ({"className": "person", "confidence": .9, "xyxy": box},)
            gt = ({"label": "person", "box": box},) if i in (0, 2, 6) else ()
            self.frames[i] = Frame(f"toy:{i}", t, 100, 100, gt, det, det)
        self.local = Profile((20.0,), (), 0)
        self.remote = Profile((250.0,), (), 0)

    def core(self, **kwargs):
        return HybridFlowReplayCore(self.pts, self.frames, (0, 2, 6),
                                    self.local, self.remote,
                                    lambda key: self.images[int(key.split(':')[1])],
                                    price=0, flow_scale=1, **kwargs)

    def test_flow_moves_remote_box_to_current_gt(self):
        replay = self.core(flow_step_ms=0, flow_setup_ms=0, ring_capacity=7)
        replay.reset(seed=7)
        _, reward, done, info = replay.step(REMOTE)
        self.assertTrue(done)
        self.assertEqual(info["visible_source_key"], "toy:2")
        self.assertAlmostEqual(reward, 1.0)
        self.assertEqual(replay.flow_diagnostics["expired"], 0)

    def test_tracker_time_is_added_to_remote_completion(self):
        quick = self.core(flow_step_ms=0, flow_setup_ms=0, ring_capacity=7)
        slow = self.core(flow_step_ms=30, flow_setup_ms=5, ring_capacity=7)
        quick.reset(seed=7)
        slow.reset(seed=7)
        quick.step(REMOTE)
        slow.step(REMOTE)
        early = [t for t in quick.trace if t[1] == "published" and t[3] == REMOTE][0][0]
        late = [t for t in slow.trace if t[1] == "published" and t[3] == REMOTE][0][0]
        self.assertEqual(late-early, 95)

    def test_expired_source_is_not_published(self):
        replay = self.core(flow_step_ms=0, flow_setup_ms=0, ring_capacity=2)
        replay.reset(seed=7)
        replay.step(REMOTE)
        self.assertGreaterEqual(replay.flow_diagnostics["expired"], 1)
        self.assertNotIn("toy:2", [t[2] for t in replay.trace if t[1] == "published"])

    def test_current_gt_or_detection_does_not_change_prior_observation(self):
        one = self.core(flow_step_ms=0, flow_setup_ms=0)
        first, _ = one.reset(seed=7)
        altered = dict(self.frames)
        original = altered[2]
        altered[2] = Frame(original.key, original.time_ms, 100, 100,
                           ({"label": "person", "box": (0, 0, 10, 10)},),
                           (), ())
        two = HybridFlowReplayCore(self.pts, altered, (0, 2, 6), self.local,
                                   self.remote, lambda key: self.images[int(key.split(':')[1])],
                                   price=0, flow_step_ms=0, flow_setup_ms=0,
                                   flow_scale=1)
        second, _ = two.reset(seed=7)
        self.assertEqual(first, second)

    def test_gym_adapter_replays_deterministically(self):
        episode = HybridEpisode("toy", self.pts, self.frames, (0, 2, 6))
        images = {f"toy:{i}": cv2.resize(image, (50, 50))
                  for i, image in enumerate(self.images)}
        env = HybridFlowQualityEnv(episode, self.local, self.remote,
                                   lambda key: images[key], price=.07, seed=7)
        check_env(env, skip_render_check=True)

    def test_episode_pool_rotates_and_seeded_reset_rewinds(self):
        first_frames = {i: Frame(f"first:{i}", f.time_ms, f.width, f.height,
                                 f.truth, f.local, f.remote)
                        for i, f in self.frames.items()}
        first = HybridEpisode("first", self.pts, first_frames, (0, 2, 6))
        second_frames = {i: Frame(f"second:{i}", f.time_ms, f.width, f.height,
                                  f.truth, f.local, f.remote)
                         for i, f in self.frames.items()}
        second = HybridEpisode("second", self.pts, second_frames, (0, 2, 6))
        images = {f"{name}:{i}": cv2.resize(image, (50, 50))
                  for name in ("first", "second")
                  for i, image in enumerate(self.images)}
        env = HybridFlowEpisodePoolEnv((first, second), self.local, self.remote,
                                       lambda episode: lambda key: images[key],
                                       price=.07, seed=7)
        self.assertEqual(env.reset(seed=7)[1]["video_id"], "first")
        self.assertEqual(env.reset()[1]["video_id"], "second")
        self.assertEqual(env.reset(seed=7)[1]["video_id"], "first")


if __name__ == "__main__":
    unittest.main()
