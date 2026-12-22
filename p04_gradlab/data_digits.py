"""Spoken digits as 78 numbers each, and the ways to split them.

What it is: P2's feature store for FSDD (3,000 clips, 6 speakers), cut into
train, validation and test in two ways.

Why it exists in a voice agent: the official split shares speakers between
training and test. A phone agent mostly hears people it has never heard.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from p02_features.store import load_store

N_DIGITS = 10
VALIDATION_TAKES = 5       # the first five training takes of each digit and speaker


@dataclass
class Split:
    name: str
    x: np.ndarray
    y: np.ndarray
    x_val: np.ndarray
    y_val: np.ndarray
    x_test: np.ndarray
    y_test: np.ndarray


def cut(store, name: str, train: np.ndarray, val: np.ndarray, test: np.ndarray) -> Split:
    x, y = store["embedding"].astype(np.float64), store["digit"].astype(int)
    return Split(name, x[train], y[train], x[val], y[val], x[test], y[test])


def official() -> Split:
    """FSDD's own split: takes 0 to 4 are the test. Validation is takes 5 to 9."""
    store = load_store("fsdd")
    test = store["split"] == "test"
    val = ~test & (store["take"] < 2 * VALIDATION_TAKES)
    return cut(store, "official", ~test & ~val, val, test)


def speaker_out() -> list[Split]:
    """Six splits. Each tests on one speaker the model has never heard."""
    store = load_store("fsdd")
    folds = []
    for speaker in np.unique(store["speaker"]):
        test = store["speaker"] == speaker
        val = ~test & (store["take"] < VALIDATION_TAKES)
        folds.append(cut(store, str(speaker), ~test & ~val, val, test))
    return folds
