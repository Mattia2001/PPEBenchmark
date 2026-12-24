"""Small, explicit routing scheduler used for replay-only hysteresis tests."""

from __future__ import annotations

import math

from quality_env import LOCAL, REMOTE


class ProbabilityHysteresis:
    """Keep the current route inside the ambiguity band around P(REMOTE)=0.5.

    This is an evaluation-time controller, not a change to the trained policy.
    It has no minimum holding time: a sufficiently strong probability can
    switch immediately at the next decision tick.
    """

    def __init__(self, half_width=0.05):
        if not 0 <= half_width < 0.5:
            raise ValueError("half_width must be in [0, 0.5)")
        self.half_width = float(half_width)

    def choose(self, p_remote, current_mode):
        if not math.isfinite(p_remote) or not 0 <= p_remote <= 1:
            raise ValueError("p_remote must be a finite probability")
        if current_mode not in (LOCAL, REMOTE):
            raise ValueError("Invalid current mode")
        if current_mode == LOCAL:
            return REMOTE if p_remote >= 0.5 + self.half_width else LOCAL
        return LOCAL if p_remote < 0.5 - self.half_width else REMOTE
