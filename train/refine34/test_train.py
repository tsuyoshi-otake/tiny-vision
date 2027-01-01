import unittest
import numpy as np
from train import pairs, fit


class TestTraining(unittest.TestCase):
    def test_mining_never_crosses_photo_or_stage(self):
        y = np.array([1, 0, 0, 1, 0, 1])
        ids = np.array([4, 4, 4, 5, 5, 6])
        primary = np.array([0, 1, 0, 1, 1, 0])
        shared = np.array([1, 0, 0, 0, 0, 0])
        selected = pairs(y, ids, np.zeros((6, 2)), shared, np.ones(6), primary)
        self.assertEqual(selected.tolist(), [[0, 2], [0, 2], [3, 4]])

    def test_mismatched_group_does_not_affect_matched_fit(self):
        samples = np.random.default_rng(34).normal(size=(250, 44))
        samples[:, 0] = np.repeat(np.arange(50), 5)
        samples[:, 1] = samples[:, 0] % 3
        samples[:, 2:5] = samples[:, 2:5] > 0
        samples[:, 5] = 1
        trained, stats = fit(samples, 'matched')
        rest = samples[samples[:, 1] != 2]
        self.assertEqual(fit(rest, 'matched'), (trained, stats))
        self.assertEqual(len(trained), 23)
        self.assertEqual(stats['examples'], len(rest))


if __name__ == '__main__':
    unittest.main()
