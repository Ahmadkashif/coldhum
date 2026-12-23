"""The SNR estimator: fit, sweep the learning rate, and measure the error.

What it is: the experiment behind the regression tables. It fits P3's dev talks
and tests on talks it has never heard.

Why it exists in a voice agent: seven cheap numbers are enough to tell a quiet
room from a noisy one to within a few dB.
"""
from __future__ import annotations

import numpy as np

from p04_gradlab import data_snr
from p04_gradlab.learn.linreg import (Scaler, curvature, descend, largest_stable_rate, mean_absolute_error, solve,
                                      with_bias)

SWEEP = (0.01, 0.1, 0.9, 1.05)       # fractions of the largest stable rate; the last one diverges
MATCH_STEPS = 60_000
SWEEP_STEPS = 400


def design(standardize: bool = True) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    (x, y), (x_test, y_test) = data_snr.load("dev"), data_snr.load("test")
    if standardize:
        scaler = Scaler.fit(x)
        x, x_test = scaler(x), scaler(x_test)
    return with_bias(x), y, with_bias(x_test), y_test


def bowl(standardize: bool) -> dict:
    """Shape of the loss surface, and how far 400 steps get at half the largest stable rate."""
    a, y, _, _ = design(standardize)
    eigen, rate = curvature(a), largest_stable_rate(a)
    losses = descend(a, y, 0.5 * rate, SWEEP_STEPS)[1]
    best = float(np.mean((a @ solve(a, y) - y) ** 2))
    return {"standardized": standardize, "eigenvalues": eigen.tolist(), "condition": float(eigen[0] / eigen[-1]),
            "largest_rate": rate, "losses": losses.tolist(), "best_loss": best}


def run(lr: float | None = None, steps: int = MATCH_STEPS) -> dict:
    a, y, a_test, y_test = design()
    limit = largest_stable_rate(a)
    exact = solve(a, y)
    walked, _ = descend(a, y, lr or 0.9 * limit, steps)
    guess = a_test @ walked
    levels = np.round(y_test / 5) * 5
    return {"exact": exact.tolist(), "walked": walked.tolist(), "largest_gap": float(np.abs(exact - walked).max()),
            "steps": steps, "lr": lr or 0.9 * limit, "limit": limit,
            "mae": mean_absolute_error(guess, y_test), "mae_mean": mean_absolute_error(np.full(len(y_test), y.mean()), y_test),
            "mae_by_snr": {f"{v:.0f}": mean_absolute_error(guess[levels == v], y_test[levels == v]) for v in np.unique(levels)},
            "truth": y_test.tolist(), "guess": guess.tolist(),
            "sweep": {str(f): descend(a, y, f * limit, SWEEP_STEPS)[1].tolist() for f in SWEEP},
            "bowls": [bowl(True), bowl(False)]}
