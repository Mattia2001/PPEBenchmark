import unittest

from quality_env import LOCAL, REMOTE
from scheduler_smoothing import ProbabilityHysteresis


class HysteresisTests(unittest.TestCase):
    def test_band_preserves_route_and_strong_signal_switches(self):
        scheduler = ProbabilityHysteresis(.05)
        self.assertEqual(scheduler.choose(.53, LOCAL), LOCAL)
        self.assertEqual(scheduler.choose(.47, REMOTE), REMOTE)
        self.assertEqual(scheduler.choose(.55, LOCAL), REMOTE)
        self.assertEqual(scheduler.choose(.44, REMOTE), LOCAL)

    def test_zero_band_matches_argmax(self):
        scheduler = ProbabilityHysteresis(0)
        self.assertEqual(scheduler.choose(.51, LOCAL), REMOTE)
        self.assertEqual(scheduler.choose(.49, REMOTE), LOCAL)


if __name__ == "__main__":
    unittest.main()
