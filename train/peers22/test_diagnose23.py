"""Small fixtures for diagnose23. No images or training caches are required."""
import unittest

import numpy as np

from diagnose23 import clip, cluster, iou


class StageTests(unittest.TestCase):
    def test_suppression_and_cap(self):
        # The second cell belongs to the first cluster. The third is independent.
        cells = np.array([[0, 0, 10, 10, 1], [2, 0, 10, 10, 1], [50, 1, 10, 10, 0]], float)
        states, boxes = cluster(cells, 1)
        np.testing.assert_array_equal(states, [2, 1, 0])
        np.testing.assert_allclose(boxes, [[16/35, 0, 10, 10]])

    def test_local_pass_keeps_both_seeds(self):
        # IoU 3/7 is suppressed in the standard pass and retained at .47.
        cells = np.array([[0, 0, 10, 8, 1], [4, 0, 10, 8, .5]])
        normal, _ = cluster(cells, 2)
        local, boxes = cluster(cells, 2, .47)
        np.testing.assert_array_equal(normal, [2, 1])
        np.testing.assert_array_equal(local, [2, 2])
        np.testing.assert_array_equal(boxes, cells[:, :4])

    def test_clip_before_matching(self):
        cells = np.array([[-5, -2, 15, 12, 1], [25, 30, 15, 12, 0]])
        target = np.array([0, 0, 5, 10])
        boxes = clip(cells, (30, 40))
        np.testing.assert_array_equal(boxes, [[0, 0, 10, 10], [25, 30, 5, 10]])
        np.testing.assert_array_equal(iou(boxes, target), [.5, 0])

    def test_empty_branch(self):
        states, boxes = cluster(np.empty((0, 5)), 15)
        self.assertEqual(states.shape, (0,))
        self.assertEqual(boxes.shape, (0, 4))


if __name__ == '__main__':
    unittest.main()
