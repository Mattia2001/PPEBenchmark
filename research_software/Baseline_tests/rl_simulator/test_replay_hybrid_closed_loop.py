"""Causality and handover tests for the dense-window hybrid replay."""

import unittest

from quality_env import Frame, LOCAL, REMOTE, Profile
from replay_hybrid_closed_loop import class_f1, simulate


def frame(index, time_ms, area):
    edge = area ** 0.5 * 100
    person = {"className": "person", "confidence": .9,
              "xyxy": [0, 0, edge, edge]}
    return Frame(f"toy:{index}", time_ms, 100, 100, (), (person,), (person,))


class HybridReplayTests(unittest.TestCase):
    def test_visible_glove_f1_uses_current_ground_truth(self):
        truth = ({"label": "gloves", "box": (10, 10, 20, 20)},)
        old = ({"className": "gloves", "confidence": .9, "xyxy": (70, 70, 80, 80)},)
        self.assertEqual(class_f1(truth, old, "gloves"), 0.0)
        self.assertEqual(class_f1(truth, (), "gloves"), 0.0)
        self.assertEqual(class_f1((), (), "gloves"), 1.0)

    def test_current_detection_is_not_in_observation(self):
        pts = [0.0, 1000.0, 2000.0]
        available = {0: frame(0, 0, .1), 1: frame(1, 1000, .9),
                     2: frame(2, 2000, .2)}
        seen = []

        def choose(obs, state, start, index):
            seen.append((index, obs[9], bool(start)))
            return LOCAL, state

        decisions, jobs, ticks = simulate(
            pts, available, set(available), set(available), set(),
            (Profile((50.0,), (), 0), Profile((200.0,), (), 0)), choose)
        self.assertAlmostEqual(seen[0][1], .1)
        self.assertNotAlmostEqual(seen[0][1], .9)
        self.assertEqual([x[2] for x in seen], [True, False])
        self.assertEqual(len(decisions), 2)
        self.assertEqual(len(jobs), 3)
        self.assertEqual(len(ticks), 3)

    def test_remote_result_cannot_rewind_newer_local_overlay(self):
        pts = [0.0, 1000.0, 1100.0, 1300.0]
        available = {i: frame(i, pts[i], .1) for i in range(len(pts))}

        def choose(obs, state, start, index):
            return (REMOTE if index == 1 else LOCAL), state

        _, jobs, ticks = simulate(
            pts, available, {0, 1, 2}, set(available), set(),
            (Profile((50.0,), (), 0), Profile((200.0,), (), 0)), choose)
        remote = next(job for job in jobs if job["source_index"] == 1)
        self.assertEqual(remote["outcome"], "stale")
        self.assertGreaterEqual(ticks[-1]["visible_source_index"], 2)
        self.assertTrue(all(t["age_ms"] is None or t["age_ms"] >= 0 for t in ticks))

    def test_no_prediction_means_no_intermediate_job(self):
        pts = [0.0, 1000.0, 2000.0]
        available = {0: frame(0, 0, .1), 2: frame(2, 2000, .2)}
        _, jobs, ticks = simulate(
            pts, available, {0, 2}, set(available), set(),
            (Profile((50.0,), (), 0), Profile((200.0,), (), 0)),
            lambda obs, state, start, index: (LOCAL, state))
        self.assertEqual([j["source_index"] for j in jobs], [0, 2])
        self.assertEqual(len(ticks), 2)


if __name__ == "__main__":
    unittest.main()
