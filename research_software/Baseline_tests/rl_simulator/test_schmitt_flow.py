"""Schmitt controller's two thresholds and reset-to-local behavior."""

import unittest

from quality_env import LOCAL, REMOTE
from replay_frozen_threshold_flow import schmitt_action


class SchmittTests(unittest.TestCase):
    def test_hysteresis_and_exact_boundaries(self):
        mode = LOCAL
        trace = []
        for p in (.39, .42, .41, .40, .39, .41, .38, .39, .42):
            mode = schmitt_action(mode, p, .42, .39)
            trace.append(mode)
        self.assertEqual(trace, [LOCAL, REMOTE, REMOTE, REMOTE,
                                 LOCAL, LOCAL, LOCAL, LOCAL, REMOTE])

    def test_invalid_thresholds(self):
        for on, off in ((.4, .4), (.3, .4), (1.1, .2), (.5, -.1)):
            with self.assertRaises(ValueError):
                schmitt_action(LOCAL, .5, on, off)


if __name__ == "__main__":
    unittest.main()
