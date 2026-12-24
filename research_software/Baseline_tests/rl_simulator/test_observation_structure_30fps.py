"""Structural observation relationships, including a slow-remote counterexample."""

import unittest

from hybrid_quality_env import HybridReplayCore
from quality_env import Frame, Profile, REMOTE


class ObservationStructureTests(unittest.TestCase):
    def test_mode_and_last_action_duplicate_but_source_route_can_differ(self):
        person = ({"className": "person", "xyxy": (0., 0., 20., 30.),
                   "confidence": .9},)
        frames = {i: Frame(f"toy:{i}", i*1000., 40, 40, (), person, person)
                  for i in range(4)}
        local = Profile((10.,), (), 0.)
        remote = Profile((2500.,), (), 0.)
        core = HybridReplayCore(tuple(i*1000. for i in range(4)), frames,
                                (0, 1, 2, 3), local, remote, .07, 1)
        obs, _ = core.reset(1)
        self.assertEqual((obs[1], obs[3], obs[7]), (0., 0., 0.))
        obs, _, done, _ = core.step(REMOTE)
        self.assertFalse(done)
        self.assertEqual((obs[1], obs[3]), (1., 1.))
        self.assertEqual(obs[2], 1.)  # Remote request still in flight.
        self.assertEqual(obs[7], 0.)  # Visible result remains LOCAL.


if __name__ == "__main__":
    unittest.main()
