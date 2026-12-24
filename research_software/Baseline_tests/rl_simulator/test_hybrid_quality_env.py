"""Reward timing, causal observations and scheduler tests for the 30 FPS env."""

import unittest

from gymnasium.utils.env_checker import check_env

from hybrid_quality_env import (HybridEpisode, HybridEpisodePoolEnv,
                                HybridQualityEnv, HybridReplayCore)
from quality_env import Frame, LOCAL, REMOTE, Profile


def detection(name="person", box=(10, 10, 30, 30)):
    return {"className": name, "confidence": .9, "xyxy": box}


def frame(index, time_ms, box=(10, 10, 30, 30), truth_box=None):
    truth = () if truth_box is None else ({"label": "person", "box": truth_box},)
    prediction = (detection(box=box),)
    return Frame(f"toy:{index}", time_ms, 100, 100, truth, prediction, prediction)


class HybridQualityTests(unittest.TestCase):
    def test_price_is_per_interval_not_per_remote_request(self):
        pts = (0, 100, 200, 300, 400)
        frames = {i: frame(i, pts[i], truth_box=(10, 10, 30, 30)) for i in range(5)}
        core = HybridReplayCore(pts, frames, (0, 2, 4),
                                Profile((20.0,), (), 0), Profile((20.0,), (), 0), .07)
        core.reset(seed=7)
        _, reward, done, info = core.step(REMOTE)
        self.assertTrue(done)
        self.assertEqual(info["admitted_remote_in_interval"], 2)
        self.assertAlmostEqual(info["visible_macro_f1"], 1.0)
        self.assertAlmostEqual(info["remote_interval_price"], .07)
        self.assertAlmostEqual(reward, .93)

    def test_visible_quality_uses_next_gt_not_source_gt_or_current_prediction(self):
        pts = (0, 100, 200, 300, 400)
        frames = {i: frame(i, pts[i], truth_box=(10, 10, 30, 30)) for i in range(5)}
        frames[4] = frame(4, 400, box=(70, 70, 90, 90),
                          truth_box=(70, 70, 90, 90))
        core = HybridReplayCore(pts, frames, (0, 2, 4),
                                Profile((20.0,), (), 0), Profile((20.0,), (), 0), 0)
        core.reset(seed=7)
        _, reward, _, info = core.step(LOCAL)
        self.assertEqual(info["visible_source_key"], "toy:3")
        self.assertEqual(reward, .75)  # Person is missed; three absent PPE classes are correct.
        self.assertEqual(info["evaluation_frame_key"], "toy:4")

    def test_current_detection_and_intermediate_truth_cannot_leak(self):
        pts = (0, 100, 200, 300, 400)
        base = {i: frame(i, pts[i], truth_box=(10, 10, 30, 30)) for i in range(5)}
        changed = dict(base)
        changed[2] = frame(2, 200, box=(70, 70, 90, 90),
                           truth_box=(70, 70, 90, 90))
        changed[3] = frame(3, 300, box=(10, 10, 30, 30),
                           truth_box=(70, 70, 90, 90))
        profile = Profile((20.0,), (), 0)
        first = HybridReplayCore(pts, base, (0, 2, 4), profile, profile, 0)
        second = HybridReplayCore(pts, changed, (0, 2, 4), profile, profile, 0)
        obs_a, _ = first.reset(seed=7)
        obs_b, _ = second.reset(seed=7)
        self.assertEqual(obs_a, obs_b)  # Decision 2 cannot see its own prediction.
        self.assertEqual(first.step(LOCAL)[1], second.step(LOCAL)[1])

    def test_out_of_order_remote_cannot_rewind_local(self):
        pts = (0, 1000, 1100, 1300)
        frames = {i: frame(i, pts[i], truth_box=(10, 10, 30, 30)) for i in range(4)}
        core = HybridReplayCore(pts, frames, tuple(range(4)),
                                Profile((50.0,), (), 0), Profile((200.0,), (), 0), .07)
        core.reset(seed=7)
        core.step(REMOTE)
        _, _, done, info = core.step(LOCAL)
        self.assertTrue(done)
        self.assertEqual(core.discarded_stale, 1)
        self.assertEqual(info["visible_source_key"], "toy:2")

    def test_gymnasium_contract_and_deterministic_reset(self):
        pts = (0, 100, 200, 300, 400)
        frames = {i: frame(i, pts[i], truth_box=(10, 10, 30, 30)) for i in range(5)}
        profile = Profile((20.0, 30.0), (), 0)
        env = HybridQualityEnv(pts, frames, (0, 2, 4), profile, profile, .07)
        check_env(env, skip_render_check=True)
        first, _ = env.reset(seed=19)
        reward_a = env.step(REMOTE)[1]
        second, _ = env.reset(seed=19)
        reward_b = env.step(REMOTE)[1]
        self.assertTrue((first == second).all())
        self.assertEqual(reward_a, reward_b)

    def test_episode_pool_rotates_only_on_unseeded_reset(self):
        pts = (0, 100, 200, 300, 400)
        first = {i: frame(i, pts[i], truth_box=(10, 10, 30, 30)) for i in range(5)}
        second = {i: Frame(f"second:{i}", pts[i], 100, 100,
                           first[i].truth, first[i].local, first[i].remote)
                  for i in range(5)}
        episodes = (HybridEpisode("first", pts, first, (0, 2, 4)),
                    HybridEpisode("second", pts, second, (0, 2, 4)))
        profile = Profile((20.0,), (), 0)
        env = HybridEpisodePoolEnv(episodes, profile, profile, .07, seed=7)
        _, a = env.reset(seed=11)
        _, again = env.reset(seed=11)
        _, b = env.reset()
        self.assertEqual((a["video_id"], again["video_id"], b["video_id"]),
                         ("first", "first", "second"))
        check_env(env, skip_render_check=True)


if __name__ == "__main__":
    unittest.main()
