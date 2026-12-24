"""Parity tests: memoization may change runtime, never replay semantics."""

import unittest

import cv2
import numpy as np

from hybrid_flow_env import HybridFlowReplayCore
from hybrid_quality_env import HybridEpisode
from memoized_box_flow import TrajectoryCache
from quality_env import Frame, Profile, LOCAL, REMOTE


class MemoizedFlowParity(unittest.TestCase):
    def test_same_boxes_and_rewards_across_actions_and_seeds(self):
        detection = ({"className": "person", "xyxy": (8., 8., 24., 36.),
                      "confidence": .9},)
        truth = ({"label": "person", "box": (8., 8., 24., 36.)},)
        # Texture makes LK nontrivial. Motion is causal and deterministic.
        rng = np.random.default_rng(11)
        images = {i: np.roll(rng.integers(0, 255, (48, 48), dtype=np.uint8),
                             i, axis=1) for i in range(14)}
        frames = {i: Frame(key=f"toy:{i}", time_ms=i*100., width=48,
                           height=48, truth=truth if i in (0, 3, 6, 9, 13) else (),
                           local=detection, remote=detection) for i in range(14)}
        ep = HybridEpisode("toy", tuple(i*100. for i in range(14)),
                           frames, (0, 3, 6, 9, 13))
        provider = lambda key: images[int(key.split(':')[1])]
        cache = TrajectoryCache(ep, provider, scale=1.)
        profile = Profile((80.,), (), 0.)
        for seed in (1, 2):
            for actions in ((LOCAL, LOCAL, LOCAL), (REMOTE, REMOTE, REMOTE),
                            (REMOTE, LOCAL, REMOTE), (LOCAL, REMOTE, LOCAL)):
                a = HybridFlowReplayCore(ep.pts_ms, ep.available,
                                         ep.decision_indices, profile, profile,
                                         provider, .07, seed, flow_scale=1.)
                b = HybridFlowReplayCore(ep.pts_ms, ep.available,
                                         ep.decision_indices, profile, profile,
                                         provider, .07, seed, flow_scale=1.,
                                         tracker_factory=cache.factory)
                oa, _ = a.reset(seed)
                ob, _ = b.reset(seed)
                np.testing.assert_allclose(oa, ob, rtol=0, atol=0)
                for action in actions:
                    oa, ra, da, ia = a.step(action)
                    ob, rb, db, ib = b.step(action)
                    np.testing.assert_allclose(oa, ob, rtol=0, atol=0)
                    self.assertEqual((ra, da, ia), (rb, db, ib))
                    self.assertEqual(a._visible_detections(), b._visible_detections())
        self.assertGreater(cache.hits, 0)


if __name__ == "__main__":
    unittest.main()
