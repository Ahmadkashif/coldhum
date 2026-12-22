"""Digits: train the two models on the official split and on unseen speakers.

What it is: the experiment behind the digit tables, the learning curves and the
confusion matrices, next to P2's nearest-average baseline.

Why it exists in a voice agent: a trained model must earn its place against a
baseline that needs no training at all.
"""
from __future__ import annotations

import numpy as np

from p02_features.embed import distances
from p04_gradlab.data_digits import N_DIGITS, Split, official, speaker_out
from p04_gradlab.learn.calibrate import DEFAULT_BINS, ece, fit_temperature, nll, top_label
from p04_gradlab.learn.linreg import Scaler
from p04_gradlab.learn.train import TrainConfig, fit

CONFIGS = {"softmax": TrainConfig(epochs=60, lr=0.1, l2=1e-3),
           "mlp": TrainConfig(epochs=60, lr=0.1, l2=1e-3, hidden=(64,))}


def nearest_average(split: Split) -> float:
    """P2's baseline: each digit's average clip, cosine distance, standardized features."""
    x, y = np.vstack([split.x, split.x_val]), np.r_[split.y, split.y_val]
    scaler = Scaler.fit(x)
    centroids = np.array([scaler(x)[y == d].mean(axis=0) for d in range(N_DIGITS)])
    return float(np.mean(distances(scaler(split.x_test), centroids).argmin(axis=1) == split.y_test))


def confusion(truth: np.ndarray, guess: np.ndarray) -> np.ndarray:
    """Rows are the spoken digit, columns the guess."""
    table = np.zeros((N_DIGITS, N_DIGITS), dtype=int)
    np.add.at(table, (truth, guess), 1)
    return table


# [S13, S14] one split, one model: accuracy, curves, and scores kept for calibration
def run_split(split: Split, config: TrainConfig) -> dict:
    fitted = fit(split.x, split.y, config, N_DIGITS, split.x_val, split.y_val)
    scores, val = fitted.scores(split.x_test), fitted.scores(split.x_val)
    t = fit_temperature(val, split.y_val)
    before, after = top_label(scores, split.y_test), top_label(scores, split.y_test, t)
    return {"split": split.name, "accuracy": float(before[1].mean()), "best_epoch": fitted.best_epoch,
            "train_accuracy": fitted.history[fitted.best_epoch - 1]["train_acc"], "history": fitted.history,
            "confusion": confusion(split.y_test, scores.argmax(axis=1)).tolist(), "temperature": t,
            "ece": ece(*before, DEFAULT_BINS), "ece_t": ece(*after, DEFAULT_BINS),
            "nll": nll(scores, split.y_test), "nll_t": nll(scores, split.y_test, t),
            "scores": scores.round(4).tolist(), "truth": split.y_test.tolist()}


def run(models: list[str], which: str, overrides: dict) -> dict:
    """{'baseline': {split: accuracy}, 'models': {model: [one result per split]}}."""
    splits = [official()] if which == "official" else speaker_out()
    return {"baseline": {s.name: nearest_average(s) for s in splits},
            "models": {m: [run_split(s, CONFIGS[m].with_(**overrides.get(m, {}))) for s in splits] for m in models}}
