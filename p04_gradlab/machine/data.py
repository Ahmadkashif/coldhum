"""Machine clips as numbers: four feature sets and three ways to test.

What it is: P2's features for the MIMII recordings, plus the bookkeeping that
decides which clips are a machine's healthy reference, which train, and which
test.

Why it exists in a voice agent: the honest question is always the same. Does it
work on a caller, or a machine, that it has never met?

Every protocol is scored on the same clips. The first two healthy blocks of each
machine are its reference and are never scored.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from p02_features.faults import add_gain
from p02_features.store import load_store

LEVEL_COLUMN = 0             # the first of the 78 numbers moves with a volume change
REFERENCE_BLOCKS = 2         # 50 clips of 10 s: about 8 minutes of a healthy machine
GAIN_FAULT_DB = 12.0
N_BLOCK_FOLDS = 5
FEATURE_SETS = ("level", "all", "shape", "level+shape")
FEATURE_LABELS = {"level": "loudness only", "all": "all 78 numbers", "shape": "level removed (77)",
                  "level+shape": "loudness + level removed"}
PROTOCOLS = ("unseen", "unseen-ref", "known")
PROTOCOL_LABELS = {"unseen": "1. unseen machine", "unseen-ref": "2. unseen, with a healthy reference",
                   "known": "3. known machine, new blocks"}


@dataclass
class Machines:
    """One row per clip."""
    vectors: np.ndarray        # P2's 78 numbers
    level_db: np.ndarray
    machine: np.ndarray
    faulty: np.ndarray         # 1 = failing
    block: np.ndarray          # neighbouring clips share a block, unique across machines
    reference: np.ndarray      # True for the healthy reference clips
    clip_id: np.ndarray

    def keep(self, rows: np.ndarray) -> "Machines":
        return Machines(*(getattr(self, f)[rows] for f in self.__dataclass_fields__))

    @property
    def ids(self) -> list[str]:
        return [str(m) for m in np.unique(self.machine)]


def load(kind: str = "fan", reference_blocks: int = REFERENCE_BLOCKS) -> Machines:
    store = load_store(f"mimii_{kind}")
    faulty, block = store["label"].astype(int), store["block"].astype(int)
    machine = store["machine_id"].astype(str)
    names = np.array([f"{m}-{'bad' if f else 'good'}-{b:02d}" for m, f, b in zip(machine, faulty, block)])
    return Machines(store["embedding"].astype(np.float64), store["level_dbfs"].astype(np.float64), machine, faulty, names,
                    (faulty == 0) & (block < reference_blocks), store["clip_id"])


# [S17] what "normal" means depends on the protocol
def healthy_zero(data: Machines, protocol: str, train_machines: list[str]) -> tuple[np.ndarray, np.ndarray]:
    """For each clip, the healthy average to subtract: (78 numbers, level).

    unseen: one average over the training machines, because the new one is unknown.
    otherwise: the machine's own healthy reference clips.
    """
    vectors, levels = np.empty_like(data.vectors), np.empty_like(data.level_db)
    for m in data.ids:
        source = np.isin(data.machine, train_machines) if protocol == "unseen" else data.machine == m
        rows = data.reference & source
        vectors[data.machine == m] = data.vectors[rows].mean(axis=0)
        levels[data.machine == m] = data.level_db[rows].mean()
    return vectors, levels


# [S17] four feature sets, to separate loudness from the rest of the sound
def feature_matrix(data: Machines, features: str, protocol: str, train_machines: list[str]) -> np.ndarray:
    """Differences from healthy. Loudness gets a second column, its distance, since faults go both ways."""
    zero_vectors, zero_levels = healthy_zero(data, protocol, train_machines)
    level = data.level_db - zero_levels
    loudness, vectors = np.c_[level, np.abs(level)], data.vectors - zero_vectors
    shape = np.delete(vectors, LEVEL_COLUMN, axis=1)
    return {"level": loudness, "all": vectors, "shape": shape, "level+shape": np.c_[loudness, shape]}[features]


def turn_up(data: Machines, rows: np.ndarray, gain_db: float = GAIN_FAULT_DB) -> Machines:
    """Planted fault: these clips were recorded with the microphone turned up."""
    n_mels = load_store("mimii_fan").config["n_mels"]
    louder = add_gain(data.vectors, n_mels, gain_db)
    changed = data.keep(np.arange(len(data.faulty)))
    changed.vectors = np.where(rows[:, None], louder, data.vectors)
    changed.level_db = data.level_db + gain_db * rows
    return changed


def block_folds(data: Machines, seed: int, n_folds: int = N_BLOCK_FOLDS, by_clip: bool = False) -> np.ndarray:
    """A fold number per clip. Blocks stay whole unless `by_clip`, the planted mistake."""
    rng, folds = np.random.default_rng(seed), np.empty(len(data.faulty), dtype=int)
    if by_clip:
        return rng.permutation(len(folds)) % n_folds
    for prefix in sorted({b[:-3] for b in data.block}):           # each machine, healthy and failing apart
        blocks = sorted({b for b in data.block if b.startswith(prefix)})
        for i, b in enumerate(rng.permutation(blocks)):
            folds[data.block == b] = i % n_folds
    return folds
