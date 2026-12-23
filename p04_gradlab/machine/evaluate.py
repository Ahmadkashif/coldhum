"""Train and test the machine classifier under each protocol.

What it is: for every test machine, choose the settings on the other machines
only, fit a temperature on them, train, then score the clips never touched.

Why it exists in a voice agent: choosing settings on the test set is the most
common way to fool yourself. Here the test machine is locked away until the end.
"""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, replace
from multiprocessing import get_context

import numpy as np

from p04_gradlab import DEFAULT_SEED, MAX_WORKERS
from p04_gradlab.learn.calibrate import fit_temperature, nll, softmax
from p04_gradlab.learn.train import TrainConfig, fit
from p04_gradlab.machine import data as md
from p04_gradlab.machine.metrics import block_draws, interval, summarise

MODELS = ("softmax", "mlp")
L2_GRID = (1e-3, 1e-2, 1e-1)
HIDDEN_GRID = {"softmax": ((),), "mlp": ((8,), (32,))}
BASE = TrainConfig(lr=0.05, epochs=40, batch=32)


@dataclass(frozen=True)
class Job:
    """One row of the results table."""
    kind: str = "fan"
    protocol: str = "unseen"
    features: str = "all"
    model: str = "softmax"
    inject: str = "none"
    seed: int = DEFAULT_SEED
    reference_blocks: int = md.REFERENCE_BLOCKS


def grid(model: str, seed: int) -> list[TrainConfig]:
    return [replace(BASE, hidden=h, l2=l2, seed=seed) for h in HIDDEN_GRID[model] for l2 in L2_GRID]


def held_out_scores(x: np.ndarray, y: np.ndarray, groups: np.ndarray, config: TrainConfig) -> np.ndarray:
    """Scores for every row, each from a model that never saw the row's group."""
    scores = np.empty((len(y), 2))
    for g in np.unique(groups):
        out = groups == g
        scores[out] = fit(x[~out], y[~out], config, 2).scores(x[out])
    return scores


# [S17] choose the settings without the test machine
def choose(x: np.ndarray, y: np.ndarray, groups: np.ndarray, model: str, seed: int) -> tuple[TrainConfig, np.ndarray]:
    """The setting with the lowest held-out loss, plus its held-out scores for the temperature."""
    tried = [(c, held_out_scores(x, y, groups, c)) for c in grid(model, seed)]
    return min(tried, key=lambda t: nll(t[1], y))


def outer_folds(data: md.Machines, job: Job) -> tuple[np.ndarray, np.ndarray]:
    """(test fold per clip, inner group per clip)."""
    if job.protocol == "known":
        folds = md.block_folds(data, job.seed, by_clip=job.inject == "random-split")
        return folds, folds
    machines = np.unique(data.machine, return_inverse=True)[1]
    return machines, machines


def run_job(job: Job) -> dict:
    """Out-of-sample probability of failing for every scored clip, plus per-machine measures."""
    full = md.load(job.kind, job.reference_blocks)
    scored = ~full.reference
    folds, inner = outer_folds(full, job)
    p, p_blocks, p_machines = (np.full(len(folds), np.nan) for _ in range(3))
    settings = []
    for f in np.unique(folds[scored]):
        test, train = scored & (folds == f), scored & (folds != f)
        data = md.turn_up(full, test) if job.inject == "gain" else full
        x = md.feature_matrix(data, job.features, job.protocol, list(np.unique(full.machine[train])))
        y = full.faulty[train]
        if job.inject == "shuffled-labels":
            y = np.random.default_rng(job.seed).permutation(y)
        config, held_out = choose(x[train], y, inner[train], job.model, job.seed)
        by_block = md.block_folds(full, job.seed)[train]
        t_blocks = fit_temperature(held_out_scores(x[train], y, by_block, config), y)
        t_machines = fit_temperature(held_out, y)
        scores = fit(x[train], y, config, 2).scores(x[test])
        p[test], p_blocks[test], p_machines[test] = (softmax(scores / t)[:, 1] for t in (1.0, t_blocks, t_machines))
        settings.append({"fold": int(f), "hidden": list(config.hidden), "l2": config.l2, "t_blocks": t_blocks,
                         "t_machines": t_machines})
    return package(job, full.keep(scored), p[scored], p_blocks[scored], p_machines[scored], settings)


def package(job: Job, data: md.Machines, p, p_blocks, p_machines, settings: list[dict]) -> dict:
    """Everything the tables, plots and deck need, ready for JSON."""
    rows = {}
    for m in data.ids:
        here = data.machine == m
        rows[m] = summarise(p[here], p_machines[here], data.faulty[here])
        rows[m]["ece_t_blocks"] = summarise(p[here], p_blocks[here], data.faulty[here])["ece_t"]
        rows[m]["always_healthy"] = float(np.mean(data.faulty[here] == 0))
    mean = {k: float(np.mean([r[k] for r in rows.values()])) for k in next(iter(rows.values()))}
    return {**job.__dict__, "machines": rows, "mean": mean, "settings": settings, "clip_id": data.clip_id.tolist(),
            "machine": data.machine.tolist(), "faulty": data.faulty.tolist(), "block": data.block.tolist(),
            "level_db": data.level_db.tolist(), "p": p.tolist(), "p_blocks": p_blocks.tolist(),
            "p_machines": p_machines.tolist()}


def run_jobs(jobs: list[Job], workers: int = 1) -> list[dict]:
    if min(workers, MAX_WORKERS) <= 1:
        return [run_job(j) for j in jobs]
    with ProcessPoolExecutor(min(workers, MAX_WORKERS), get_context("spawn")) as pool:
        return list(pool.map(run_job, jobs))


def mean_metric(result: dict, metric: str, rows: np.ndarray) -> float:
    """A metric averaged over machines, on a chosen set of rows."""
    machine, y = np.array(result["machine"])[rows], np.array(result["faulty"])[rows]
    p, pt = np.array(result["p"])[rows], np.array(result["p_machines"])[rows]
    return float(np.mean([summarise(p[machine == m], pt[machine == m], y[machine == m])[metric] for m in np.unique(machine)]))


def with_interval(result: dict, metric: str, seed: int = DEFAULT_SEED) -> tuple[float, float]:
    draws = block_draws(np.array(result["block"]), seed)
    return interval([mean_metric(result, metric, d) for d in draws])


# [S20] does the sound's shape add anything to a loudness meter?
def gain_over(result: dict, baseline: dict, metric: str = "auc", seed: int = DEFAULT_SEED) -> dict[str, float]:
    """Difference in a metric on the same clips, with a paired block interval."""
    rows = np.arange(len(result["p"]))
    draws = block_draws(np.array(result["block"]), seed)
    low, high = interval([mean_metric(result, metric, d) - mean_metric(baseline, metric, d) for d in draws])
    return {"difference": mean_metric(result, metric, rows) - mean_metric(baseline, metric, rows), "low": low, "high": high}
