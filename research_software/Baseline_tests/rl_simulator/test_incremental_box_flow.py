"""Causal buffer, on-arrival catch-up, one-step continuation tests."""

import unittest

import cv2
import numpy as np

from incremental_box_flow import IncrementalBoxFlow


class IncrementalFlowTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(9)
        source = np.zeros((100, 100), dtype=np.uint8)
        source[20:60, 20:60] = rng.integers(0, 256, (40, 40), dtype=np.uint8)
        self.images = [cv2.warpAffine(source, np.float32([[1, 0, 2*i], [0, 1, i]]),
                                      (100, 100)) for i in range(4)]
        self.box = {"className": "person", "confidence": .9,
                    "xyxy": (20, 20, 60, 60)}

    def test_catch_up_then_tick(self):
        flow = IncrementalBoxFlow(100, 100, scale=1, capacity=4)
        for i in range(3):
            flow.push(i, self.images[i])
        self.assertTrue(flow.arrival(0, (self.box,)))
        boxes, status, key = flow.boxes()
        self.assertEqual(key, 0)
        self.assertAlmostEqual(boxes[0]["xyxy"][0], 24, delta=1)
        flow.push(3, self.images[3])
        boxes, status, key = flow.boxes()
        self.assertAlmostEqual(boxes[0]["xyxy"][0], 26, delta=1)
        self.assertIn(status[0], ("tracked", "expanded"))

    def test_expired_source_is_rejected(self):
        flow = IncrementalBoxFlow(100, 100, scale=1, capacity=2)
        for i in range(3):
            flow.push(i, self.images[i])
        self.assertFalse(flow.arrival(0, (self.box,)))
        self.assertEqual(flow.boxes()[0], ())

    def test_stale_reply_does_not_replace_newer(self):
        flow = IncrementalBoxFlow(100, 100, scale=1, capacity=4)
        for i in range(3):
            flow.push(i, self.images[i])
        self.assertTrue(flow.arrival(1, (self.box,)))
        self.assertFalse(flow.arrival(0, (self.box,)))
        self.assertEqual(flow.boxes()[2], 1)


if __name__ == "__main__":
    unittest.main()
