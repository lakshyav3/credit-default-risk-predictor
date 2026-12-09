"""Logistic regression trained with mini-batch SGD."""
from __future__ import annotations

import numpy as np


def sigmoid(z: np.ndarray) -> np.ndarray:
    z = np.asarray(z, dtype=float)
    pos = z >= 0
    out = np.empty_like(z, dtype=float)
    out[pos] = 1.0 / (1.0 + np.exp(-z[pos]))
    exp_z = np.exp(z[~pos])
    out[~pos] = exp_z / (1.0 + exp_z)
    return out


def log_loss(w: np.ndarray, b: float, X: np.ndarray, y: np.ndarray, l2: float = 0.0) -> float:
    z = X @ w + b
    p = np.clip(sigmoid(z), 1e-15, 1.0 - 1e-15)
    ce = -np.mean(y * np.log(p) + (1.0 - y) * np.log(1.0 - p))
    reg = 0.5 * l2 * float(np.dot(w, w))
    return float(ce + reg)


def gradient(
    w: np.ndarray, b: float, X: np.ndarray, y: np.ndarray, l2: float = 0.0
) -> tuple[np.ndarray, float]:
    n = len(y)
    p = sigmoid(X @ w + b)
    diff = p - y
    grad_w = (X.T @ diff) / n + l2 * w
    grad_b = float(np.mean(diff))
    return grad_w, grad_b


class LogisticRegressionSGD:
    def __init__(self, lr=0.1, epochs=30, batch_size=64, l2=0.0, seed=0):
        self.lr, self.epochs, self.batch_size, self.l2, self.seed = lr, epochs, batch_size, l2, seed
        self.w_: np.ndarray | None = None
        self.b_: float = 0.0
        self.history_: list[float] = []

    def fit(self, X: np.ndarray, y: np.ndarray) -> "LogisticRegressionSGD":
        n, d = X.shape
        self.w_ = np.zeros(d, dtype=float)
        self.b_ = 0.0
        self.history_ = []
        rng = np.random.default_rng(self.seed)

        for _ in range(self.epochs):
            perm = rng.permutation(n)
            X_shuf, y_shuf = X[perm], y[perm]
            for start in range(0, n, self.batch_size):
                Xb = X_shuf[start : start + self.batch_size]
                yb = y_shuf[start : start + self.batch_size]
                gw, gb = gradient(self.w_, self.b_, Xb, yb, self.l2)
                self.w_ -= self.lr * gw
                self.b_ -= self.lr * gb
            self.history_.append(log_loss(self.w_, self.b_, X, y, self.l2))
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        if self.w_ is None:
            raise RuntimeError("Model must be fit before predict_proba")
        return sigmoid(X @ self.w_ + self.b_)

    def predict(self, X: np.ndarray, threshold: float = 0.5) -> np.ndarray:
        return (self.predict_proba(X) >= threshold).astype(int)

    def explain(self, x_row: np.ndarray, feature_names: list[str], top_k: int = 3) -> list[tuple[str, float]]:
        if self.w_ is None:
            raise RuntimeError("Model must be fit before explain")
        contribs = self.w_ * np.asarray(x_row, dtype=float)
        order = np.argsort(np.abs(contribs))[::-1][:top_k]
        return [(feature_names[i], float(contribs[i])) for i in order]

    def save(self, path: str) -> None:
        if self.w_ is None:
            raise RuntimeError("Model must be fit before save")
        np.savez(path, w=self.w_, b=np.array(self.b_), history=np.array(self.history_))

    @classmethod
    def load(cls, path: str) -> "LogisticRegressionSGD":
        data = np.load(path)
        obj = cls()
        obj.w_ = data["w"]
        obj.b_ = float(data["b"])
        obj.history_ = data["history"].tolist()
        return obj