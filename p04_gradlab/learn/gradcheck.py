"""Check a hand-written gradient against a nudge.

What it is: move one weight a tiny bit up and down, see how much the loss
changes, and compare that slope with the formula. It works for any function.

Why it exists in a voice agent: a wrong gradient rarely crashes. The model
still learns, only worse, and nobody notices. This check notices.
"""
from __future__ import annotations

from typing import Callable

import numpy as np

DEFAULT_NUDGE = 1e-5     # near the best trade between curve error and rounding error
PASS_BELOW = 1e-6        # relative error that counts as a match in 64-bit floats


# [S7] slope from two nearby points
def numeric_gradient(loss: Callable[[], float], array: np.ndarray, nudge: float = DEFAULT_NUDGE) -> np.ndarray:
    """Central difference for each entry of `array`, which `loss` reads. The array is restored."""
    gradient = np.zeros_like(array)
    for index in np.ndindex(array.shape):
        original = array[index]
        array[index] = original + nudge
        above = loss()
        array[index] = original - nudge
        below = loss()
        array[index] = original
        gradient[index] = (above - below) / (2 * nudge)
    return gradient


def relative_error(a: np.ndarray, b: np.ndarray) -> float:
    """Distance between two gradients, relative to their size. 0 is a perfect match."""
    size = np.linalg.norm(a) + np.linalg.norm(b)
    return float(np.linalg.norm(a - b) / size) if size > 0 else 0.0


def check_parameters(loss: Callable[[], float], params: dict[str, np.ndarray], grads: dict[str, np.ndarray],
                     nudge: float = DEFAULT_NUDGE) -> dict[str, float]:
    """Relative error for every named parameter."""
    return {name: relative_error(numeric_gradient(loss, value, nudge), grads[name]) for name, value in params.items()}
