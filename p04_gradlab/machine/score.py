"""Score one recording: the chance that this machine is failing.

What it is: train on every fan we have, then score a WAV. With a folder of
healthy recordings of the same machine, the score is relative to that machine.

Why it exists in a voice agent: this is what a technician would run on site. It
also restates the probability for a world where faults are rare.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from p01_phoneline.console import heading, kv
from p01_phoneline.io import load_audio, to_mono
from p01_phoneline.resample import resample_to
from p02_features.embed import WIDEBAND_CONFIG, embed
from p02_features.store import level_dbfs
from p04_gradlab import DEFAULT_SEED
from p04_gradlab.learn.calibrate import shift_prior, softmax
from p04_gradlab.learn.train import fit
from p04_gradlab.machine import data as md
from p04_gradlab.machine.evaluate import choose

NEW = "new"


def features_of(path: Path) -> tuple[np.ndarray, float]:
    x, rate = load_audio(path)
    x = to_mono(x)
    x = x if rate == WIDEBAND_CONFIG.sr else resample_to(x, rate, WIDEBAND_CONFIG.sr)
    return embed(x, WIDEBAND_CONFIG), level_dbfs(x)


def add_clips(data: md.Machines, paths: list[Path], reference: bool) -> md.Machines:
    """Append recordings of a new machine to the table."""
    vectors, levels = zip(*(features_of(p) for p in paths))
    n = len(paths)
    extra = md.Machines(np.array(vectors), np.array(levels), np.full(n, NEW), np.zeros(n, int), np.full(n, "new-good-00"),
                        np.full(n, reference), np.array([p.name for p in paths]))
    return md.Machines(*(np.concatenate([getattr(data, f), getattr(extra, f)]) for f in md.Machines.__dataclass_fields__))


# [S2] one recording in, one probability out
def score_file(path: Path, reference: Path | None, features: str, model: str) -> tuple[float, float]:
    """(probability of failing, share of failing clips in training)."""
    known = md.load("fan")
    data = known
    if reference:
        healthy = sorted(reference.glob("*.wav"))
        if not healthy:
            raise FileNotFoundError(f"no WAV files in {reference}")
        data = add_clips(data, healthy, reference=True)
    data = add_clips(data, [path], reference=False)
    protocol = "unseen-ref" if reference else "unseen"
    x = md.feature_matrix(data, features, protocol, known.ids)
    train = ~data.reference & (data.machine != NEW)
    y, groups = data.faulty[train], np.unique(data.machine[train], return_inverse=True)[1]
    config, _ = choose(x[train], y, groups, model, DEFAULT_SEED)
    p = softmax(fit(x[train], y, config, 2).scores(x[-1:]))[0, 1]
    return float(p), float(y.mean())


def run_score(args) -> None:
    p, trained_rate = score_file(args.input, args.reference, args.features, args.model)
    heading(f"{args.input.name}")
    kv("healthy reference", "yes" if args.reference else "none: compared with the average training fan")
    kv("chance of failing, as trained", f"{100 * p:.1f}", "%")
    kv("share of failing clips in training", f"{100 * trained_rate:.0f}", "%")
    restated = float(shift_prior(np.array([p]), trained_rate, args.prior)[0])
    kv(f"chance of failing if {100 * args.prior:g}% of machines fail", f"{100 * restated:.1f}", "%")
    print("The recording must be made at the same microphone volume as the training clips.")
    print("Trained on four fans, not on compressors. Read REPORT.md before trusting this number.")
