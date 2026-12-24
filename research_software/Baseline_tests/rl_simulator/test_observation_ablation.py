"""The 21f projection removes exactly one coordinate and preserves semantics."""

import unittest

import gymnasium as gym
import numpy as np

from observation_ablation import DropLastActionRemote, FEATURES_21F


class Toy22(gym.Env):
    def __init__(self):
        self.action_space = gym.spaces.Discrete(2)
        self.observation_space = gym.spaces.Box(0., 30., shape=(22,),
                                                dtype=np.float32)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        return np.arange(22, dtype=np.float32), {}

    def step(self, action):
        return np.arange(22, dtype=np.float32), 1., True, False, {}


class AblationTests(unittest.TestCase):
    def test_only_last_action_is_removed_at_reset_and_step(self):
        env = DropLastActionRemote(Toy22())
        expected = np.asarray([0, 1, 2, *range(4, 22)], dtype=np.float32)
        obs, _ = env.reset(seed=10)
        np.testing.assert_array_equal(obs, expected)
        obs, reward, done, truncated, _ = env.step(0)
        np.testing.assert_array_equal(obs, expected)
        self.assertEqual((reward, done, truncated), (1., True, False))
        self.assertEqual(env.observation_space.shape, (21,))
        self.assertEqual(len(FEATURES_21F), 21)


if __name__ == "__main__":
    unittest.main()
