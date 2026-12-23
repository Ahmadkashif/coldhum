"""Does "90% sure" mean right 9 times in 10?

What it is: reliability bins, expected calibration error (ECE), temperature
scaling fitted by gradient descent, and the information measures behind
cross-entropy.

Why it exists in a voice agent: the agent confirms, acts or hands over based on
a probability. Accuracy alone does not say whether that probability is honest.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from p04_gradlab import EPS
from p04_gradlab.learn.softmax import log_softmax, negative_log_likelihood, softmax

NATS_PER_BIT = np.log(2.0)
DEFAULT_BINS = 10
MIN_LOG_T, MAX_LOG_T = np.log(0.05), np.log(100.0)


@dataclass
class Bin:
    low: float
    high: float
    count: int
    confidence: float     # mean stated probability
    accuracy: float       # share that came true


# [S16] group predictions by stated confidence, then compare with what happened
def reliability(confidence: np.ndarray, correct: np.ndarray, n_bins: int = DEFAULT_BINS) -> list[Bin]:
    """Equal-width bins over 0 to 1. Empty bins are left out."""
    which = np.minimum((confidence * n_bins).astype(int), n_bins - 1)
    bins = []
    for b in range(n_bins):
        rows = which == b
        if rows.any():
            bins.append(Bin(b / n_bins, (b + 1) / n_bins, int(rows.sum()), float(confidence[rows].mean()),
                            float(correct[rows].mean())))
    return bins


def ece(confidence: np.ndarray, correct: np.ndarray, n_bins: int = DEFAULT_BINS) -> float:
    """Average gap between stated and real accuracy, weighted by how many clips sit in each bin."""
    return sum(b.count * abs(b.confidence - b.accuracy) for b in reliability(confidence, correct, n_bins)) / len(confidence)


def top_label(scores: np.ndarray, y: np.ndarray, temperature: float = 1.0) -> tuple[np.ndarray, np.ndarray]:
    """Confidence in the chosen class, and whether that class was right."""
    p = softmax(scores / temperature)
    return p.max(axis=1), p.argmax(axis=1) == y


def temperature_gradient(scores: np.ndarray, y: np.ndarray, log_t: float) -> float:
    """d loss / d log T = mean(score of the truth - expected score) / T."""
    p = softmax(scores / np.exp(log_t))
    return float(np.mean(scores[np.arange(len(y)), y] - (p * scores).sum(axis=1)) / np.exp(log_t))


# [S16] one number, fitted on held-out examples, that softens or sharpens every answer
def fit_temperature(scores: np.ndarray, y: np.ndarray, lr: float = 0.5, steps: int = 500) -> float:
    """Gradient descent on log T, so T stays positive. The order of the classes never changes."""
    log_t = 0.0
    for _ in range(steps):
        log_t = float(np.clip(log_t - lr * temperature_gradient(scores, y, log_t), MIN_LOG_T, MAX_LOG_T))
    return float(np.exp(log_t))


def nll(scores: np.ndarray, y: np.ndarray, temperature: float = 1.0) -> float:
    return negative_log_likelihood(log_softmax(scores / temperature), y)


def _in_unit(nats: np.ndarray, unit: str) -> np.ndarray:
    if unit not in ("nats", "bits"):
        raise ValueError("unit must be nats or bits")
    return nats / NATS_PER_BIT if unit == "bits" else nats


# [S12] three measures that always add up: cross-entropy = entropy + KL
def entropy(p: np.ndarray, unit: str = "nats") -> np.ndarray:
    """How unsure a distribution is. 0 when it is certain."""
    return _in_unit(-np.sum(np.where(p > 0, p * np.log(np.maximum(p, 1e-300)), 0.0), axis=-1), unit)


def cross_entropy(p: np.ndarray, q: np.ndarray, unit: str = "nats") -> np.ndarray:
    """Average surprise when the truth is p and you believed q."""
    return _in_unit(-np.sum(np.where(p > 0, p * np.log(np.maximum(q, 1e-300)), 0.0), axis=-1), unit)


def kl(p: np.ndarray, q: np.ndarray, unit: str = "nats") -> np.ndarray:
    """The extra surprise caused by believing q instead of p. Never negative."""
    ratio = np.log(np.maximum(p, 1e-300)) - np.log(np.maximum(q, 1e-300))
    return _in_unit(np.sum(np.where(p > 0, p * ratio, 0.0), axis=-1), unit)


def shift_prior(p_faulty: np.ndarray, trained_rate: float, real_rate: float) -> np.ndarray:
    """Restate a probability for a world where faults are rarer (or more common) than in training."""
    odds = p_faulty / np.maximum(1 - p_faulty, EPS)
    odds = odds * (real_rate / (1 - real_rate)) / (trained_rate / (1 - trained_rate))
    return odds / (1 + odds)
