"""Every figure in the report and the deck, drawn from saved results.

What it is: one function per figure, in P1's plot style.
Why it exists in a voice agent: a learning curve or a reliability diagram shows
at a glance what a single score hides.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from p01_phoneline.plots import INK_2, SERIES_COLORS, SPECTRO_CMAP, new_figure, save_figure
from p04_gradlab import OUTPUT_DIR
from p04_gradlab.learn.calibrate import reliability

BLUE, ORANGE, GREEN, PURPLE = SERIES_COLORS


def _save(fig, name: str) -> Path:
    return save_figure(fig, name, OUTPUT_DIR / f"{name}.png")


def moons_scores(weights: list[float], hidden: int, points: np.ndarray) -> np.ndarray:
    """The scalar network again, on a whole grid at once. Weight order: per neuron, inputs then bias."""
    sizes, h, at = [2, hidden, hidden, 1], points, 0
    for i, (a, b) in enumerate(zip(sizes, sizes[1:])):
        block = np.array(weights[at:at + b * (a + 1)]).reshape(b, a + 1)
        at += b * (a + 1)
        h = h @ block[:, :a].T + block[:, a]
        h = np.tanh(h) if i < 2 else h
    return h[:, 0]


def moons(saved: dict) -> Path:
    fig, axes = new_figure(1, 4, 2.6)
    points, labels = np.array(saved["points"]), np.array(saved["labels"])
    gx, gy = np.meshgrid(np.linspace(-1.6, 2.6, 160), np.linspace(-1.2, 1.7, 120))
    shots = saved["snapshots"]
    for ax, shot in zip(axes.flat, [shots[0], shots[4], shots[10], shots[-1]]):
        z = moons_scores(shot["weights"], saved["hidden"], np.c_[gx.ravel(), gy.ravel()]).reshape(gx.shape)
        ax.contourf(gx, gy, z > 0, levels=[-0.5, 0.5, 1.5], colors=["#fbe3d8", "#dbe8f8"])
        for sign, color in ((-1, ORANGE), (1, BLUE)):
            ax.scatter(*points[labels == sign].T, s=9, color=color)
        ax.set_title(f"step {shot['step']}: {100 * saved['history'][shot['step']]['accuracy']:.0f}% right", loc="left")
        ax.grid(False)
    return _save(fig, "moons")


def snr(r: dict) -> Path:
    fig, axes = new_figure(1, 3, 3.2)
    ax = axes[0, 0]
    ax.scatter(r["truth"], r["guess"], s=8, color=BLUE, alpha=0.6)
    ax.plot([0, 20], [0, 20], color=INK_2, ls="--", lw=1)
    ax.set(xlabel="true SNR (dB)", ylabel="guessed SNR (dB)")
    ax.set_title(f"200 new recordings: {r['mae']:.1f} dB mean error", loc="left")
    for (fraction, losses), color in zip(r["sweep"].items(), (GREEN, BLUE, PURPLE, ORANGE)):
        axes[0, 1].semilogy(losses, color=color, label=f"{fraction} x limit")
    axes[0, 1].set(xlabel="step", ylabel="loss (dB squared)", ylim=(1, 1e6))
    axes[0, 1].set_title("Learning rate: one step too far", loc="left")
    axes[0, 1].legend()
    for b, color, name in zip(r["bowls"], (BLUE, ORANGE), ("standardized", "raw")):
        axes[0, 2].semilogy(np.array(b["losses"]) - b["best_loss"], color=color, label=f"{name}, condition {b['condition']:.0e}")
    axes[0, 2].set(xlabel="step", ylabel="loss above the best possible")
    axes[0, 2].set_title("Same data, same method", loc="left")
    axes[0, 2].legend()
    return _save(fig, "snr")


def digits(split: str, r: dict) -> Path:
    if split != "official":
        return _speakers(r)
    fig, axes = new_figure(1, 4, 3.0)
    for i, (m, res) in enumerate(r["models"].items()):
        h, ax = res[0]["history"], axes[0, i]
        ax.plot([e["train_loss"] for e in h], color=BLUE, label="training")
        ax.plot([e["val_loss"] for e in h], color=ORANGE, label="validation")
        ax.set(xlabel="epoch", ylabel="loss (nats)", ylim=(0, 1.5))
        ax.set_title(f"{m} learning curve", loc="left")
        ax.legend()
        ax = axes[0, 2 + i]
        ax.imshow(np.sqrt(res[0]["confusion"]), cmap=SPECTRO_CMAP)
        ax.set(xlabel="guess", ylabel="spoken", xticks=range(10), yticks=range(10))
        ax.set_title(f"{m}: {100 * res[0]['accuracy']:.1f}% right", loc="left")
        ax.grid(False)
    return _save(fig, "digits_official")


def _speakers(r: dict) -> Path:
    fig, axes = new_figure(1, 1, 3.0)
    ax, names = axes[0, 0], list(r["baseline"])
    series = {"nearest average": list(r["baseline"].values())} | {m: [s["accuracy"] for s in v] for m, v in r["models"].items()}
    for i, ((name, values), color) in enumerate(zip(series.items(), (INK_2, BLUE, ORANGE))):
        ax.bar(np.arange(len(names)) + 0.27 * (i - 1), 100 * np.array(values), 0.25, color=color, label=name)
    ax.set(xticks=range(len(names)), ylabel="digits right (%)", ylim=(0, 100))
    ax.set_xticklabels(names)
    ax.set_title("Each speaker, when the model has never heard them", loc="left")
    ax.legend(ncols=3)
    return _save(fig, "digits_speakers")


def draw_reliability(ax, bins: list[dict], color: str, title: str) -> None:
    ax.plot([0, 1], [0, 1], color=INK_2, ls="--", lw=1)
    ax.bar([(b["low"] + b["high"]) / 2 for b in bins], [b["accuracy"] for b in bins], 0.092, color=color, alpha=0.35)
    ax.scatter([b["confidence"] for b in bins], [b["accuracy"] for b in bins],
               s=[8 + 60 * b["count"] / max(c["count"] for c in bins) for b in bins], color=color, zorder=3)
    ax.set(xlim=(0, 1), ylim=(0, 1), xlabel="what the model said", ylabel="how often it was so")
    ax.set_title(title, loc="left")


def calibration(out: dict) -> Path:
    fig, axes = new_figure(1, 4, 2.9)
    panels = (("official_softmax", "same speakers"), ("speaker_out_softmax", "new speakers"))
    for i, (key, name) in enumerate(panels):
        for j, (bins, color, tag) in enumerate((("bins", BLUE, "ece"), ("bins_t", ORANGE, "ece_t"))):
            draw_reliability(axes[0, 2 * i + j], out[key][bins], color,
                             f"{name}, {'with T' if j else 'raw'}: ECE {out[key][tag]:.3f}")
    return _save(fig, "calibration_digits")


def machine(kind: str, results: list[dict]) -> Path:
    """Level against probability, and one reliability diagram per protocol, softmax on all 78 numbers."""
    from p04_gradlab.store import pick
    fig, axes = new_figure(1, 4, 3.1)
    first = pick(results, protocol="unseen", features="all", model="softmax")
    ids, level, faulty = np.array(first["machine"]), np.array(first["level_db"]), np.array(first["faulty"])
    jitter = np.random.default_rng(0).uniform(-0.32, 0.32, len(ids))
    for value, color, name in ((0, BLUE, "healthy"), (1, ORANGE, "failing")):
        rows = faulty == value
        axes[0, 0].scatter(np.unique(ids, return_inverse=True)[1][rows] + jitter[rows], level[rows], s=4, color=color, label=name, alpha=0.6)
    axes[0, 0].set(xticks=range(4), ylabel="loudness (dBFS)", xlabel=kind)
    axes[0, 0].set_xticklabels(np.unique(ids))
    axes[0, 0].set_title("Faults go louder and quieter", loc="left")
    axes[0, 0].legend(markerscale=2)
    for ax, protocol in zip(axes[0, 1:], ("unseen", "unseen-ref", "known")):
        r = pick(results, protocol=protocol, features="all", model="softmax")
        bins = [b.__dict__ for b in reliability(np.array(r["p"]), np.array(r["faulty"]))]
        draw_reliability(ax, bins, BLUE, f"{protocol}: ECE {r['mean']['ece']:.2f}")
        ax.set(xlabel="stated chance of failing", ylabel="share really failing")
    return _save(fig, f"machine_{kind}")
