"""Small, explicit helpers for a first recurrent-PPO pilot.

No test video is loaded. The training pool consists of whole train videos,
not random frames, so recurrent state is reset only at true episode boundaries.
"""

from __future__ import annotations

from dataclasses import dataclass

from quality_env import LOCAL, REMOTE, QualityRoutingEnv, ReplayCore


@dataclass(frozen=True)
class ReplaySpec:
    video_id: str
    frames: tuple


class EpisodePoolEnv(QualityRoutingEnv):
    """Cycle through complete train videos on reset; never use validation here."""

    def __init__(self, episodes, local_profile, remote_profile, price=0.05, seed=0,
                 min_dwell_ms=0, dwell_feature=None):
        self.episodes = tuple(episodes)
        if not self.episodes or any(len(ep.frames) < 2 for ep in self.episodes):
            raise ValueError("Training requires nonempty, complete video episodes")
        if len({ep.video_id for ep in self.episodes}) != len(self.episodes):
            raise ValueError("Duplicate train video id")
        self.next_episode = 0
        self.reset_counter = 0
        self.local_profile = local_profile
        self.remote_profile = remote_profile
        self.price = price
        self.seed_value = seed
        self.min_dwell_ms = min_dwell_ms
        self.dwell_feature = dwell_feature
        super().__init__(self.episodes[0].frames, local_profile, remote_profile,
                         price=price, seed=seed, min_dwell_ms=min_dwell_ms,
                         dwell_feature=dwell_feature)

    def reset(self, *, seed=None, options=None):
        # Gymnasium's checker repeats reset(seed=same_value) and requires the
        # following transition to be identical. Ordinary reset(seed=None),
        # used between training episodes, still rotates through the videos.
        if seed is not None:
            self.next_episode = 0
            self.reset_counter = 0
        spec = self.episodes[self.next_episode]
        self.next_episode = (self.next_episode + 1) % len(self.episodes)
        episode_seed = seed if seed is not None else self.seed_value + 1009 * self.reset_counter
        self.reset_counter += 1
        self.core = ReplayCore(spec.frames, self.local_profile, self.remote_profile,
                               price=self.price, seed=self.seed_value,
                               min_dwell_ms=self.min_dwell_ms,
                               dwell_feature=self.dwell_feature)
        observation, info = super().reset(seed=episode_seed)
        return observation, {**info, "video_id": spec.video_id}


def rollout(frames, local_profile, remote_profile, price, seed, choose_action,
            min_dwell_ms=0, dwell_feature=None):
    """One full video, with an action and an LSTM state passed between ticks.

    choose_action(observation, state, episode_start) -> (action, new_state).
    Reward is summed when completions occur, not assigned to the request tick.
    """
    env = QualityRoutingEnv(frames, local_profile, remote_profile, price, seed,
                            min_dwell_ms=min_dwell_ms,
                            dwell_feature=dwell_feature)
    observation, _ = env.reset(seed=seed)
    state, episode_start = None, True
    rows = []
    for frame in frames[1:]:
        action, state = choose_action(observation, state, episode_start)
        action = int(action)
        if action not in (LOCAL, REMOTE):
            raise ValueError(f"Invalid route {action}")
        before = observation.copy()
        observation, reward, terminated, truncated, info = env.step(action)
        rows.append({
            "frame_key": frame.key,
            "source_time_ms": frame.time_ms,
            "requested": "REMOTE" if action == REMOTE else "LOCAL",
            "effective": "REMOTE" if info["effective_action"] == REMOTE else "LOCAL",
            "executed": info["executed"],
            "dwell_blocked": info["dwell_blocked"],
            "dwell_remaining_ms_before": info["dwell_remaining_ms_before"],
            "reward_received": float(reward),
            "person_area_observed": float(before[9]),
            "glove_confidence_observed": float(before[19]),
            "published_index_after_step": info["published_index"],
        })
        episode_start = False
        if terminated or truncated:
            break
    summary = {
        "steps": len(rows),
        "reward": sum(r["reward_received"] for r in rows),
        "remote_requests": sum(r[1] == "request" and r[3] == REMOTE for r in env.core.trace),
        "remote_published": sum(r[1] == "published" and r[3] == REMOTE for r in env.core.trace),
        "discarded_or_failed": sum(r[1] == "failed_or_discarded" for r in env.core.trace),
        "route_changes": sum(a["effective"] != b["effective"]
                             for a, b in zip(rows, rows[1:])),
        "blocked_switches": sum(r["dwell_blocked"] for r in rows),
    }
    return summary, rows
