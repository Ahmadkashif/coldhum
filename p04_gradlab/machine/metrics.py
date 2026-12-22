"""Scores for a detector whose classes are uneven.

What it is: accuracy, balanced accuracy, AUC, ECE and log loss for the
probability of "failing", with intervals that resample whole blocks of clips.

Why it exists in a voice agent: "71% accurate" sounds fine until you learn that
always answering "healthy" also scores 71%.
"""
from __future__ import annotations

import numpy as np
from scipy.stats import rankdata

from p04_gradlab import EPS
from p04_gradlab.learn.calibrate import ece

N_RESAMPLES = 500
METRICS = ("accuracy", "balanced", "auc", "ece", "ece_t", "nll", "nll_t")


def auc(p: np.ndarray, faulty: np.ndarray) -> float:
    """Chance that a random failing clip scores above a random healthy one. 0.5 is guessing."""
    n_bad = int(faulty.sum())
    n_good = len(faulty) - n_bad
    if n_bad == 0 or n_good == 0:
        return float("nan")
    return float((rankdata(p)[faulty == 1].sum() - n_bad * (n_bad + 1) / 2) / (n_bad * n_good))


def log_loss(p: np.ndarray, faulty: np.ndarray) -> float:
    chosen = np.where(faulty == 1, p, 1 - p)
    return float(-np.mean(np.log(np.maximum(chosen, EPS))))


def summarise(p: np.ndarray, p_t: np.ndarray, faulty: np.ndarray, n_bins: int = 10) -> dict[str, float]:
    """`p` is the raw probability of failing, `p_t` the same after temperature scaling."""
    said_faulty, truth = p > 0.5, faulty == 1
    return {"accuracy": float(np.mean(said_faulty == truth)),
            "balanced": float((said_faulty[truth].mean() + (~said_faulty[~truth]).mean()) / 2),
            "auc": auc(p, faulty), "ece": ece(p, faulty, n_bins), "ece_t": ece(p_t, faulty, n_bins),
            "nll": log_loss(p, faulty), "nll_t": log_loss(p_t, faulty)}


# [S20] clips from one block are near copies, so resample blocks, not clips
def block_draws(blocks: np.ndarray, seed: int, n: int = N_RESAMPLES) -> list[np.ndarray]:
    """Row numbers for each resample. Healthy and failing blocks are drawn apart, per machine."""
    rng, members = np.random.default_rng(seed), {b: np.flatnonzero(blocks == b) for b in np.unique(blocks)}
    strata: dict[str, list[str]] = {}
    for b in members:
        strata.setdefault(b[:-3], []).append(b)
    return [np.concatenate([members[b] for names in strata.values() for b in rng.choice(names, len(names))])
            for _ in range(n)]


def interval(values: list[float]) -> tuple[float, float]:
    """The middle 95%."""
    low, high = np.nanpercentile(values, [2.5, 97.5])
    return float(low), float(high)
