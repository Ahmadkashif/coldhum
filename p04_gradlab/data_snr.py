"""Seven numbers per noisy recording, for guessing how noisy it is.

What it is: loudness percentiles, spectral flatness and zero-crossing rate for
every clip of P3's noise benchmark, with the true signal-to-noise ratio (SNR).

Why it exists in a voice agent: a call with a poor SNR needs a slower, more
careful agent. The true SNR is never available on a live call.
"""
from __future__ import annotations

import numpy as np

from p01_phoneline.io import read_wav
from p03_endpointer.vad.bench import load_manifest
from p03_endpointer.vad.features import features_offline
from p04_gradlab import CACHE_DIR, EPS

FRAME, HOP = 320, 160          # 20 ms and 10 ms at 16 kHz
FEATURE_NAMES = ("quiet level (10th pct)", "middle level (50th pct)", "loud level (90th pct)", "flatness mean",
                 "flatness spread", "crossings mean", "crossings spread")


def spectral_flatness_db(x: np.ndarray) -> np.ndarray:
    """0 dB for white noise, far below for a pure tone. One value per 20 ms."""
    frames = x[:len(x) // FRAME * FRAME].reshape(-1, FRAME) * np.hanning(FRAME)
    power = np.abs(np.fft.rfft(frames)) ** 2 + EPS
    return 10 * np.log10(np.exp(np.log(power).mean(axis=1)) / power.mean(axis=1))


# [S8] a whole recording becomes seven numbers
def clip_features(x: np.ndarray) -> np.ndarray:
    level_db, crossings = features_offline(x, FRAME, HOP)
    flatness = spectral_flatness_db(x)
    return np.array([*np.percentile(level_db, [10, 50, 90]), flatness.mean(), flatness.std(), crossings.mean(),
                     crossings.std()])


def load(split: str) -> tuple[np.ndarray, np.ndarray]:
    """Features and true SNR in dB. Cached after the first run. dev and test hold different talks."""
    path = CACHE_DIR / f"snr_{split}.npz"
    if not path.exists():
        rows = load_manifest("noise", split)
        features = np.array([clip_features(read_wav(r["wav"])[0]) for r in rows])
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        np.savez(path, features=features, snr_db=np.array([r["snr_true_db"] for r in rows]))
    saved = np.load(path)
    return saved["features"], saved["snr_db"]
