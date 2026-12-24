"""Scheduler invariants for the 30 FPS, trace-driven timing replay."""

import unittest

from quality_env import LOCAL, REMOTE, Profile
from replay_30fps_candidate import simulate


class ThirtyFpsReplayTests(unittest.TestCase):
    def test_admission_and_publication_are_monotone(self):
        pts = [index * (1000 / 30) for index in range(60)]
        actions = {0: LOCAL, 30: REMOTE, 45: LOCAL}
        profiles = (Profile((50.0,), (), 0.0), Profile((200.0,), (), 0.0))
        summary, ticks, events = simulate(pts, actions, profiles, "work_conserving")
        self.assertEqual(summary["camera_frames"], 60)
        self.assertEqual(summary["decision_ticks"], 3)
        self.assertEqual(summary["switches"], 2)
        self.assertGreater(summary["busy_drop_remote"], 0)
        published = [row["source_index"] for row in events if row["outcome"] == "published"]
        self.assertEqual(published, sorted(set(published)))
        self.assertTrue(all(row["age_ms"] is None or row["age_ms"] >= 0 for row in ticks))

    def test_decision_only_does_not_fill_intermediate_frames(self):
        pts = [index * (1000 / 30) for index in range(60)]
        actions = {0: LOCAL, 30: REMOTE, 45: LOCAL}
        profiles = (Profile((50.0,), (), 0.0), Profile((200.0,), (), 0.0))
        summary, _, _ = simulate(pts, actions, profiles, "decision_only")
        self.assertEqual(summary["admitted_local"], 2)
        self.assertEqual(summary["admitted_remote"], 1)


if __name__ == "__main__":
    unittest.main()
