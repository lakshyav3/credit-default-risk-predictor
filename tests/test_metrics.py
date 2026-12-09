import unittest
import numpy as np
from creditrisk.metrics import accuracy, bootstrap_ci, confusion, roc_auc


class TestMetrics(unittest.TestCase):
    def test_roc_auc_perfect_random_and_ties(self):
        y = np.array([0, 0, 1, 1])
        self.assertAlmostEqual(roc_auc(y, np.array([0.1, 0.2, 0.8, 0.9])), 1.0)
        self.assertAlmostEqual(roc_auc(y, np.array([0.9, 0.8, 0.2, 0.1])), 0.0)
        self.assertAlmostEqual(roc_auc(y, np.array([0.5, 0.5, 0.5, 0.5])), 0.5)

    def test_roc_auc_single_class_raises(self):
        with self.assertRaises(ValueError):
            roc_auc(np.array([1, 1, 1]), np.array([0.2, 0.5, 0.8]))

    def test_accuracy_and_confusion(self):
        y_true = np.array([1, 0, 1, 0])
        y_pred = np.array([1, 1, 0, 0])
        self.assertAlmostEqual(accuracy(y_true, y_pred), 0.5)
        self.assertEqual(confusion(y_true, y_pred), {"tp": 1, "fp": 1, "tn": 1, "fn": 1})

    def test_bootstrap_ci_bounds(self):
        rng = np.random.default_rng(0)
        y = rng.choice([0, 1], size=300)
        scores = np.clip(y * 0.6 + rng.normal(0.2, 0.2, size=300), 0, 1)
        point = roc_auc(y, scores)
        lo, hi = bootstrap_ci(roc_auc, y, scores, n_boot=200, seed=7)
        self.assertLessEqual(lo, point)
        self.assertLessEqual(point, hi)


if __name__ == "__main__":
    unittest.main()