import os
import tempfile
import unittest
import numpy as np
from creditrisk.metrics import roc_auc
from creditrisk.model import LogisticRegressionSGD, gradient, log_loss, sigmoid


class TestModel(unittest.TestCase):
    def test_sigmoid_numerical_stability(self):
        out = sigmoid(np.array([-1000.0, 0.0, 1000.0]))
        self.assertTrue(np.all(np.isfinite(out)))
        self.assertAlmostEqual(out[0], 0.0)
        self.assertAlmostEqual(out[1], 0.5)
        self.assertAlmostEqual(out[2], 1.0)

    def test_log_loss_extreme_logits_finite(self):
        X = np.array([[1000.0], [-1000.0]])
        y = np.array([0.0, 1.0])
        loss = log_loss(np.array([1.0]), 0.0, X, y, l2=0.1)
        self.assertTrue(np.isfinite(loss))

    def test_gradient_matches_finite_difference(self):
        rng = np.random.default_rng(42)
        X = rng.normal(size=(25, 4))
        y = rng.choice([0.0, 1.0], size=25)
        w = rng.normal(size=4)
        b = -0.3
        l2 = 0.05

        gw, gb = gradient(w, b, X, y, l2=l2)
        eps = 1e-6

        num_gw = np.zeros_like(w)
        for j in range(len(w)):
            w_plus, w_minus = w.copy(), w.copy()
            w_plus[j] += eps
            w_minus[j] -= eps
            num_gw[j] = (log_loss(w_plus, b, X, y, l2) - log_loss(w_minus, b, X, y, l2)) / (2 * eps)

        num_gb = (log_loss(w, b + eps, X, y, l2) - log_loss(w, b - eps, X, y, l2)) / (2 * eps)

        self.assertTrue(np.allclose(gw, num_gw, atol=1e-5))
        self.assertAlmostEqual(gb, num_gb, places=5)

    def test_sgd_fit_predict_save_and_explain(self):
        rng = np.random.default_rng(0)
        X = rng.normal(size=(400, 3))
        true_w = np.array([2.0, -1.5, 0.8])
        probs = sigmoid(X @ true_w - 0.2)
        y = (rng.uniform(size=400) < probs).astype(int)

        clf = LogisticRegressionSGD(lr=0.2, epochs=25, batch_size=32, l2=0.01, seed=0).fit(X, y)
        self.assertLess(clf.history_[-1], clf.history_[0])

        preds = clf.predict_proba(X)
        self.assertTrue(np.all((preds >= 0.0) & (preds <= 1.0)))
        self.assertGreater(roc_auc(y, preds), 0.85)

        top = clf.explain(X[0], ["f0", "f1", "f2"], top_k=2)
        self.assertEqual(len(top), 2)

        with tempfile.TemporaryDirectory() as tmpdir:
            path = os.path.join(tmpdir, "model.npz")
            clf.save(path)
            loaded = LogisticRegressionSGD.load(path)
            self.assertTrue(np.allclose(clf.predict_proba(X), loaded.predict_proba(X)))


if __name__ == "__main__":
    unittest.main()