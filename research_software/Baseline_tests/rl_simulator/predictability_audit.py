"""Causal, one-step diagnostic; this is not the deployment policy or PPO.

Each example uses detections from frame t-1 to predict whether remote quality
minus local quality minus the remote price is positive on annotated frame t.
Video boundaries are never crossed. All ground truth is used only for labels.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from quality_env import LOCAL, REMOTE, observation, quality


# Person count/area, then count, confidence, relative area and presence for
# helmet, safety vest and gloves. These indices come from the 22-D PPO state.
FEATURE_INDICES = (8, 9, *range(10, 22))
FEATURE_NAMES = (
    "person_count", "person_area", "helmet_count", "helmet_confidence",
    "helmet_area", "helmet_present", "vest_count", "vest_confidence",
    "vest_area", "vest_present", "gloves_count", "gloves_confidence",
    "gloves_area", "gloves_present",
)
TEMPORAL_NAMES = (
    "person_area_delta_per_s", "person_area_ema", "missing_gloves_streak",
    "glove_confidence_delta", "glove_presence_switch_rate", "glove_confidence_std5",
)


@dataclass(frozen=True)
class Examples:
    x: np.ndarray
    gain: np.ndarray
    video: np.ndarray
    frame_key: tuple[str, ...]

    @property
    def label(self) -> np.ndarray:
        return (self.gain > 0).astype(np.int64)


def make_examples(episodes, source: int, price: float = 0.05) -> Examples:
    """Use only previous *published* detection surrogate from one route.

    At ~1 Hz both measured latency profiles normally finish before the next
    annotation. This audit still does not simulate pending requests, failures,
    or discarded responses; the Gymnasium environment handles those later.
    """
    if source not in (LOCAL, REMOTE):
        raise ValueError("source must be LOCAL or REMOTE")
    features, gains, videos, keys = [], [], [], []
    for episode in episodes:
        for previous, current in zip(episode.frames, episode.frames[1:]):
            state = observation(current, (previous, source, previous.time_ms),
                                current.time_ms, source, False, source,
                                previous.time_ms)
            features.append([state[index] for index in FEATURE_INDICES])
            gains.append(quality(current.truth, current.remote)
                         - quality(current.truth, current.local) - price)
            videos.append(episode.video_id)
            keys.append(current.key)
    return Examples(np.asarray(features, dtype=np.float64),
                    np.asarray(gains, dtype=np.float64),
                    np.asarray(videos), tuple(keys))


def make_temporal_examples(episodes, source: int, price: float = 0.05) -> Examples:
    """Same target/order as make_examples; add strictly prior-frame trends.

    The hypothetical route stays fixed within a video. Missing streak resets
    when no person is detected; no cross-video history or current-frame data.
    """
    if source not in (LOCAL, REMOTE):
        raise ValueError("source must be LOCAL or REMOTE")
    features, gains, videos, keys = [], [], [], []
    for episode in episodes:
        history = []
        ema_area = None
        missing_streak = 0
        for index, frame in enumerate(episode.frames):
            state = observation(frame, (frame, source, frame.time_ms),
                                frame.time_ms, source, False, source, frame.time_ms)
            base = np.asarray([state[k] for k in FEATURE_INDICES], dtype=np.float64)
            area, people, glove_conf, glove_present = state[9], state[8], state[19], state[21]
            previous = history[-1] if history else None
            seconds = (frame.time_ms - previous[0]) / 1000 if previous else 0.0
            area_delta = (area - previous[1]) / seconds if seconds > 0 else 0.0
            conf_delta = glove_conf - previous[2] if previous else 0.0
            ema_area = area if ema_area is None else 0.4 * area + 0.6 * ema_area
            missing_streak = min(missing_streak + 1, 5) if people > 0 and not glove_present else 0
            last_presence = [item[3] for item in history[-4:]] + [glove_present]
            switches = sum(a != b for a, b in zip(last_presence, last_presence[1:])) / 4
            last_conf = [item[2] for item in history[-4:]] + [glove_conf]
            temporal = (np.clip(area_delta, -1, 1), ema_area, missing_streak / 5,
                        conf_delta, switches, float(np.std(last_conf)))
            history.append((frame.time_ms, area, glove_conf, glove_present))
            if index == 0:
                saved_base, saved_temporal = base, np.asarray(temporal)
                continue
            current = frame
            # At this decision we have only the previous frame's computed state.
            # The current frame is used below solely to form the offline label.
            prior_base, prior_temporal = saved_base, saved_temporal
            features.append(np.concatenate((prior_base, prior_temporal)))
            gains.append(quality(current.truth, current.remote)
                         - quality(current.truth, current.local) - price)
            videos.append(episode.video_id)
            keys.append(current.key)
            saved_base, saved_temporal = base, np.asarray(temporal)
    return Examples(np.asarray(features, dtype=np.float64),
                    np.asarray(gains, dtype=np.float64),
                    np.asarray(videos), tuple(keys))


class Logistic:
    """Small L2-regularized logistic model with train-only scaling."""

    def __init__(self, regularization: float = 1.0):
        self.regularization = regularization

    def fit(self, x: np.ndarray, label: np.ndarray):
        self.mean = x.mean(axis=0)
        self.scale = x.std(axis=0)
        self.scale[self.scale < 1e-8] = 1.0
        z = np.column_stack((np.ones(len(x)), (x - self.mean) / self.scale))
        self.weights = np.zeros(z.shape[1])
        penalty = np.diag([0.0] + [self.regularization] * x.shape[1])
        for _ in range(60):
            probability = 1 / (1 + np.exp(-np.clip(z @ self.weights, -30, 30)))
            gradient = z.T @ (probability - label) + penalty @ self.weights
            curvature = probability * (1 - probability)
            hessian = z.T @ (z * curvature[:, None]) + penalty
            step = np.linalg.solve(hessian, gradient)
            self.weights -= step
            if np.max(np.abs(step)) < 1e-8:
                break
        return self

    def predict_proba(self, x: np.ndarray) -> np.ndarray:
        z = np.column_stack((np.ones(len(x)), (x - self.mean) / self.scale))
        return 1 / (1 + np.exp(-np.clip(z @ self.weights, -30, 30)))


def auc(label: np.ndarray, probability: np.ndarray) -> float:
    positive = probability[label == 1]
    negative = probability[label == 0]
    if not len(positive) or not len(negative):
        return float("nan")
    return float(((positive[:, None] > negative).sum()
                  + 0.5 * (positive[:, None] == negative).sum())
                 / (len(positive) * len(negative)))


def metrics(data: Examples, probability: np.ndarray) -> dict:
    label = data.label
    remote = probability >= 0.5
    return {
        "n": len(label),
        "remote_better_rate": float(label.mean()),
        "auc": auc(label, probability),
        "brier": float(np.mean((probability - label) ** 2)),
        "balanced_accuracy": float(0.5 * ((remote[label == 1].mean() if (label == 1).any() else 0)
                                           + ((~remote)[label == 0].mean() if (label == 0).any() else 0))),
        "remote_decision_rate": float(remote.mean()),
        "net_gain_per_frame": float(np.mean(data.gain * remote)),
        "always_remote_gain_per_frame": float(data.gain.mean()),
        "oracle_gain_per_frame": float(np.maximum(data.gain, 0).mean()),
    }


def leave_one_video_out(data: Examples, columns: tuple[int, ...], regularization: float):
    """Out-of-fold predictions used for training-only model selection."""
    prediction = np.empty(len(data.gain), dtype=np.float64)
    for video in np.unique(data.video):
        held_out = data.video == video
        model = Logistic(regularization).fit(data.x[~held_out][:, columns],
                                             data.label[~held_out])
        prediction[held_out] = model.predict_proba(data.x[held_out][:, columns])
    return prediction
