"""Versioned, explicit observation projection for controlled PPO ablations."""

import gymnasium as gym
import numpy as np


ORIGINAL_FEATURES = (
    "source_available", "mode_remote", "pending_remote", "last_action_remote",
    "time_since_previous_decision_s", "source_age_s", "publication_age_s",
    "source_remote", "person_count", "person_area", "helmet_count",
    "helmet_confidence", "helmet_area", "helmet_present", "vest_count",
    "vest_confidence", "vest_area", "vest_present", "gloves_count",
    "gloves_confidence", "gloves_area", "gloves_present")
DROP_LAST_ACTION = 3
FEATURES_21F = tuple(name for i, name in enumerate(ORIGINAL_FEATURES)
                     if i != DROP_LAST_ACTION)


class DropLastActionRemote(gym.ObservationWrapper):
    """Keep scheduler/reward unchanged; remove only raw observation index 3."""

    def __init__(self, env):
        super().__init__(env)
        if env.observation_space.shape != (22,):
            raise ValueError("Expected the frozen 22-feature source environment")
        self.observation_space = gym.spaces.Box(
            low=np.delete(env.observation_space.low, DROP_LAST_ACTION),
            high=np.delete(env.observation_space.high, DROP_LAST_ACTION),
            dtype=np.float32)

    def observation(self, observation):
        result = np.delete(np.asarray(observation, dtype=np.float32),
                           DROP_LAST_ACTION)
        if result.shape != (21,):
            raise AssertionError("Projected observation is not 21-dimensional")
        return result
