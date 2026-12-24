"""Fast tests runnable without Gymnasium: python -m unittest discover -s ..."""
import unittest

from quality_env import Frame, Profile, ReplayCore, quality, LOCAL, REMOTE, gym


def detection(name, score=0.9):
    return {"className": name, "confidence": score, "xyxy": (10, 10, 20, 20)}


class ReplayTests(unittest.TestCase):
    def setUp(self):
        truth = tuple({"label": name, "box": (10, 10, 20, 20)} for name in
                      ("person", "helmet", "safety_vest", "gloves"))
        local = tuple(detection(name) for name in ("person", "helmet", "safety_vest"))
        remote = local + (detection("gloves"),)
        self.frames = [Frame(f"f{i}", i*1000.0, 100, 100, truth, local, remote)
                       for i in range(4)]

    def test_quality_distinguishes_missing_ppe(self):
        self.assertEqual(quality((), ()), 1)
        self.assertEqual(quality(self.frames[0].truth, self.frames[0].remote), 1)
        self.assertEqual(quality(self.frames[0].truth, self.frames[0].local), .75)

    def test_no_future_detection_and_delayed_remote(self):
        env = ReplayCore(self.frames, Profile((40,), (), 0), Profile((1500,), (), 0), .1)
        initial = env.reset(seed=1)
        self.assertEqual(initial[0], 1)  # Forced local result has completed.
        self.assertEqual(initial[18], 0)  # No observed gloves from the future.
        _, reward, _, info = env.step(REMOTE)
        self.assertEqual(reward, 0)  # Remote result is still in flight.
        self.assertEqual(info["published_index"], 0)
        _, reward, _, info = env.step(REMOTE)  # Hold, not second request.
        self.assertEqual(info["executed"], "HOLD_REMOTE")
        self.assertAlmostEqual(reward, .9)  # Q=1 minus remote price, after completion.
        self.assertEqual(info["published_index"], 1)
        self.assertEqual(len([e for e in env.trace if e[1] == "request" and e[3] == REMOTE]), 1)

    def test_local_return_discards_old_remote_reply(self):
        env = ReplayCore(self.frames, Profile((40,), (), 0), Profile((1500,), (), 0), .1)
        env.reset(seed=1)
        env.step(REMOTE)
        env.step(LOCAL)
        self.assertEqual(env.last_published_index, 2)
        self.assertTrue(any(e[1] == "failed_or_discarded" and e[3] == REMOTE for e in env.trace))

    def test_failed_request_has_no_quality_and_pays_price(self):
        env = ReplayCore(self.frames, Profile((40,), (), 0), Profile((100,), (100,), 1), .1)
        env.reset(seed=1)
        _, reward, _, _ = env.step(REMOTE)
        self.assertAlmostEqual(reward, -.1)
        self.assertEqual(env.last_published_index, 0)

    def test_two_second_dwell_blocks_early_switch_but_not_first_remote(self):
        env = ReplayCore(self.frames, Profile((40,), (), 0),
                         Profile((100,), (), 0), .1, min_dwell_ms=2000)
        initial = env.reset(seed=1)
        self.assertEqual(len(initial), 23)
        self.assertEqual(initial[22], 0)  # Forced initial LOCAL does not lock the route.
        obs, _, _, info = env.step(REMOTE)  # t=1000 ms
        self.assertFalse(info["dwell_blocked"])
        self.assertEqual(info["effective_action"], REMOTE)
        self.assertEqual(obs[22], 1.0)  # One second remains at the next decision.
        obs, _, _, info = env.step(LOCAL)  # t=2000 ms
        self.assertTrue(info["dwell_blocked"])
        self.assertEqual(info["requested_action"], LOCAL)
        self.assertEqual(info["effective_action"], REMOTE)
        self.assertEqual(obs[3], 1.0)  # last_action reports the effective route.
        self.assertEqual(obs[22], 0.0)
        _, _, _, info = env.step(LOCAL)  # t=3000 ms
        self.assertFalse(info["dwell_blocked"])
        self.assertEqual(info["effective_action"], LOCAL)

    def test_remote_failure_allows_local_fallback_during_dwell(self):
        env = ReplayCore(self.frames, Profile((40,), (), 0),
                         Profile((100,), (100,), 1), .1, min_dwell_ms=2000)
        env.reset(seed=1)
        env.step(REMOTE)
        _, _, _, info = env.step(LOCAL)
        self.assertFalse(info["dwell_blocked"])
        self.assertEqual(info["effective_action"], LOCAL)

    @unittest.skipUnless(gym is not None, "Gymnasium not installed")
    def test_gymnasium_contract_with_dwell(self):
        from gymnasium.utils.env_checker import check_env
        from pilot_training import EpisodePoolEnv, ReplaySpec
        env = EpisodePoolEnv((ReplaySpec("toy", tuple(self.frames)),),
                             Profile((40,), (), 0), Profile((100,), (), 0),
                             seed=7, min_dwell_ms=2000)
        check_env(env, skip_render_check=True)

    def test_dwell_and_observation_dimension_are_independent(self):
        local = Profile((40,), (), 0)
        remote = Profile((100,), (), 0)
        feature_only = ReplayCore(self.frames, local, remote, .1,
                                  min_dwell_ms=0, dwell_feature=True)
        self.assertEqual(len(feature_only.reset(seed=1)), 23)
        self.assertEqual(feature_only.step(REMOTE)[0][22], 0.0)
        self.assertFalse(feature_only.step(LOCAL)[3]["dwell_blocked"])
        dwell_only = ReplayCore(self.frames, local, remote, .1,
                                min_dwell_ms=2000, dwell_feature=False)
        self.assertEqual(len(dwell_only.reset(seed=1)), 22)
        dwell_only.step(REMOTE)
        self.assertTrue(dwell_only.step(LOCAL)[3]["dwell_blocked"])

    @unittest.skipUnless(gym is not None, "Gymnasium not installed")
    def test_gymnasium_contract_for_both_ablation_cells(self):
        from gymnasium.utils.env_checker import check_env
        from pilot_training import EpisodePoolEnv, ReplaySpec
        episodes = (ReplaySpec("toy", tuple(self.frames)),)
        for dwell_ms, feature in ((0, True), (2000, False)):
            with self.subTest(dwell_ms=dwell_ms, feature=feature):
                env = EpisodePoolEnv(episodes, Profile((40,), (), 0),
                                     Profile((100,), (), 0), seed=7,
                                     min_dwell_ms=dwell_ms, dwell_feature=feature)
                check_env(env, skip_render_check=True)

    @unittest.skipUnless(gym is not None, "Gymnasium not installed")
    def test_episode_pool_seed_is_deterministic_but_training_rotates(self):
        from pilot_training import EpisodePoolEnv, ReplaySpec
        env = EpisodePoolEnv(
            (ReplaySpec("first", tuple(self.frames)),
             ReplaySpec("second", tuple(self.frames[:3]))),
            Profile((40,), (), 0), Profile((100,), (), 0), seed=7)
        obs_a, info_a = env.reset(seed=123)
        step_a = env.step(LOCAL)
        obs_b, info_b = env.reset(seed=123)
        step_b = env.step(LOCAL)
        self.assertEqual(info_a["video_id"], info_b["video_id"])
        self.assertTrue((obs_a == obs_b).all())
        self.assertTrue((step_a[0] == step_b[0]).all())
        _, rotated_info = env.reset()
        self.assertEqual(rotated_info["video_id"], "second")


if __name__ == "__main__":
    unittest.main()
