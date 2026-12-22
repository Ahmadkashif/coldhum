"""Softmax regression: a linear classifier that outputs probabilities.

What it is: one score per class, turned into probabilities, trained by
cross-entropy with a gradient worked out by hand. It is one layer of `Net`.

Why it exists in a voice agent: the last layer of a speech recogniser, a wake
word model and a language model is this exact function.
"""
from __future__ import annotations

import numpy as np


# [S11] log of softmax that cannot overflow
def log_softmax(scores: np.ndarray, subtract_max: bool = True) -> np.ndarray:
    """Taking the largest score away first changes nothing on paper and keeps exp() finite."""
    shifted = scores - scores.max(axis=1, keepdims=True) if subtract_max else scores
    return shifted - np.log(np.exp(shifted).sum(axis=1, keepdims=True))


def softmax(scores: np.ndarray) -> np.ndarray:
    return np.exp(log_softmax(scores))


def negative_log_likelihood(log_p: np.ndarray, y: np.ndarray) -> float:
    """Mean surprise at the right answer, in nats."""
    return float(-np.mean(log_p[np.arange(len(y)), y]))


# [S11] the whole derivative: probabilities minus the truth
def score_gradient(log_p: np.ndarray, y: np.ndarray) -> np.ndarray:
    """d loss / d scores = (p - one_hot(y)) / n."""
    gradient = np.exp(log_p)
    gradient[np.arange(len(y)), y] -= 1.0
    return gradient / len(y)
