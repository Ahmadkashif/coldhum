"""Linear regression two ways: solve it in one step, or walk downhill.

What it is: least squares with NumPy's solver, the same answer by gradient
descent, and the numbers that predict whether the walk is quick, slow or
explodes.

Why it exists in a voice agent: here it estimates how noisy a recording is.
The same learning-rate and scaling problems appear in every larger model.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

DIVERGED_LOSS = 1e12     # stop once the loss is this large: it will not come back


@dataclass
class Scaler:
    """Shift and scale each column to mean 0 and spread 1, using training data only."""
    mean: np.ndarray
    std: np.ndarray

    @classmethod
    def fit(cls, x: np.ndarray) -> "Scaler":
        std = x.std(axis=0)
        return cls(x.mean(axis=0), np.where(std > 1e-9, std, 1.0))

    def __call__(self, x: np.ndarray) -> np.ndarray:
        return (x - self.mean) / self.std


def with_bias(x: np.ndarray) -> np.ndarray:
    return np.c_[x, np.ones(len(x))]


def solve(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """The best weights, in one step."""
    return np.linalg.lstsq(x, y, rcond=None)[0]


# [S6] mean squared error and its slope
def loss_and_gradient(w: np.ndarray, x: np.ndarray, y: np.ndarray) -> tuple[float, np.ndarray]:
    error = x @ w - y
    return float(np.mean(error ** 2)), 2.0 * x.T @ error / len(y)


def curvature(x: np.ndarray) -> np.ndarray:
    """Eigenvalues of the loss surface, largest first: how steep the bowl is in each direction."""
    return np.linalg.eigvalsh(2.0 * x.T @ x / len(x))[::-1]


def largest_stable_rate(x: np.ndarray) -> float:
    """Above 2 / steepest curvature, each step overshoots further than the last."""
    return 2.0 / float(curvature(x)[0])


# [S7] walk downhill
def descend(x: np.ndarray, y: np.ndarray, lr: float, steps: int) -> tuple[np.ndarray, np.ndarray]:
    """Batch gradient descent from zero. Returns the weights and the loss before each step."""
    w, losses = np.zeros(x.shape[1]), []
    for _ in range(steps):
        loss, gradient = loss_and_gradient(w, x, y)
        losses.append(loss)
        if not np.isfinite(loss) or loss > DIVERGED_LOSS:
            break
        w = w - lr * gradient
    return w, np.array(losses)


def mean_absolute_error(prediction: np.ndarray, truth: np.ndarray) -> float:
    return float(np.mean(np.abs(prediction - truth)))
