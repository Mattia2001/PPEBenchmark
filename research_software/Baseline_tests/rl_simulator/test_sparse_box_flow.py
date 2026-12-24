"""Synthetic checks for LK translation, static failure and optional fallback."""

import unittest
from unittest.mock import patch

import cv2
import numpy as np

from sparse_box_flow import propagate


class SparseBoxFlowTests(unittest.TestCase):
    def test_known_translation(self):
        rng = np.random.default_rng(7)
        first = np.zeros((100, 100), dtype=np.uint8)
        first[20:60, 20:60] = rng.integers(0, 256, (40, 40), dtype=np.uint8)
        warp = np.float32([[1, 0, 4], [0, 1, 3]])
        second = cv2.warpAffine(first, warp, (100, 100))
        box = {"className": "person", "confidence": .9, "xyxy": (20, 20, 60, 60)}
        result, status = propagate((box,), [first, second], 100, 100, 1)
        self.assertIn(status[0].status, ("tracked", "expanded"))
        self.assertAlmostEqual(result[0]["xyxy"][0], 24, delta=1)
        self.assertAlmostEqual(result[0]["xyxy"][1], 23, delta=1)

    def test_blank_box_stays_static(self):
        blank = np.zeros((100, 100), dtype=np.uint8)
        box = {"className": "gloves", "confidence": .9, "xyxy": (20, 20, 30, 30)}
        result, status = propagate((box,), [blank, blank], 100, 100, 1)
        self.assertEqual(result[0]["xyxy"], (20.0, 20.0, 30.0, 30.0))
        self.assertEqual(status[0].status, "no_points")

    def test_person_fallback_is_opt_in_and_glove_only(self):
        blank = np.zeros((100, 100), dtype=np.uint8)
        person = {"className": "person", "confidence": .9, "xyxy": (10, 10, 70, 70)}
        glove = {"className": "gloves", "confidence": .8, "xyxy": (40, 40, 50, 50)}
        def fake_flow(images, box, scale):
            return ((4, 3), 5, "tracked") if box == person["xyxy"] else (None, 0, "no_points")
        with patch("sparse_box_flow._flow", side_effect=fake_flow):
            raw, _ = propagate((person, glove), [blank, blank], 100, 100, 1, False)
            fallback, status = propagate((person, glove), [blank, blank], 100, 100, 1, True)
        self.assertEqual(raw[1]["xyxy"], (40.0, 40.0, 50.0, 50.0))
        self.assertEqual(fallback[1]["xyxy"], (44.0, 43.0, 54.0, 53.0))
        self.assertEqual(status[1].status, "person_fallback")


if __name__ == "__main__":
    unittest.main()
