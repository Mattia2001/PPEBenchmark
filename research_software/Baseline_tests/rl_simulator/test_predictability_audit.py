import unittest
from dataclasses import replace
from types import SimpleNamespace

import numpy as np

from predictability_audit import make_examples, make_temporal_examples
from quality_env import Frame, LOCAL


class TemporalCausalityTests(unittest.TestCase):
    def test_current_detections_do_not_enter_current_features(self):
        person = {"className": "person", "confidence": .9,
                  "xyxy": [10., 10., 70., 90.]}
        frames = (
            Frame("toy:0", 0., 100, 100, (), (person,), (person,)),
            Frame("toy:1", 1000., 100, 100, (), (person,), (person,)),
            Frame("toy:2", 2000., 100, 100, (), (person,), (person,)),
        )
        changed = frames[:2] + (replace(frames[2], local=(), remote=()),)
        original_episode = (SimpleNamespace(video_id="toy", frames=frames),)
        changed_episode = (SimpleNamespace(video_id="toy", frames=changed),)
        for builder in (make_examples, make_temporal_examples):
            original = builder(original_episode, LOCAL)
            modified = builder(changed_episode, LOCAL)
            np.testing.assert_array_equal(original.x, modified.x)
            self.assertEqual(original.frame_key, modified.frame_key)


if __name__ == "__main__":
    unittest.main()
