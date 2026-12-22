"""Data behind the deck's sliders, and its short audio clips.

What it is: one JavaScript file with rounded numbers from the saved results,
plus three fan clips cut from MIMII.

Why it exists in a voice agent: every slider in the deck moves real numbers
from this build, so what you see there is what the code does.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from p01_phoneline.console import kv, short_path
from p01_phoneline.io import read_wav, write_wav
from p04_gradlab import data_snr, store
from p04_gradlab.demo import audio_path
from p04_gradlab.learn.linreg import Scaler, with_bias
from p04_gradlab.machine import data as md

CLIP_SECONDS = 5.0
CLIP_GAIN_DB = 20.0        # the originals are very quiet; the same gain for every clip
SPEAKER_CLIPS = 100        # per speaker, to keep the file small


def descent_problem() -> dict:
    """The SNR problem as two small tables, so the page can run gradient descent itself."""
    out = {}
    x, y = data_snr.load("dev")
    for name, features in (("standardized", Scaler.fit(x)(x)), ("raw", x)):
        a = with_bias(features)
        out[name] = {"hessian": (2 * a.T @ a / len(y)).tolist(), "slope": (2 * a.T @ y / len(y)).tolist(), "offset": float(np.mean(y ** 2))}
    return out


def digit_sets() -> dict:
    """Class scores for the calibration slider: known speakers, and a sample of new ones."""
    known = store.load("digits_official")["models"]["softmax"][0]
    folds = store.load("digits_speaker_out")["models"]["softmax"]
    rng = np.random.default_rng(0)
    new_scores, new_truth = [], []
    for f in folds:
        rows = rng.choice(len(f["truth"]), SPEAKER_CLIPS, replace=False)
        new_scores += np.array(f["scores"])[rows].round(2).tolist()
        new_truth += np.array(f["truth"])[rows].tolist()
    return {"known": {"scores": np.round(known["scores"], 2).tolist(), "truth": known["truth"], "t": known["temperature"]},
            "new": {"scores": new_scores, "truth": new_truth, "t": float(np.mean([f["temperature"] for f in folds]))}}


def machine_sets(kind: str) -> dict:
    results = store.load_machine(f"machine_{kind}")
    first = results[0]
    return {"machine": first["machine"], "faulty": first["faulty"], "level": [round(v, 1) for v in first["level_db"]],
            "results": [{"protocol": r["protocol"], "features": r["features"], "t": [s["t_machines"] for s in r["settings"]],
                         "p": [round(v, 3) for v in r["p"]], "pt": [round(v, 3) for v in r["p_machines"]], "mean": r["mean"],
                         "auc": {m: v["auc"] for m, v in r["machines"].items()}}
                        for r in results if r["model"] == "softmax"]}


def pick_clips() -> dict[str, tuple[str, float]]:
    """A healthy clip and a failing clip of fan 06 the headline model gets wrong, and one of fan 04 it gets right."""
    r = store.pick(store.load_machine("machine_fan"), protocol="unseen", features="all", model="softmax")
    machine, faulty, p = np.array(r["machine"]), np.array(r["faulty"]), np.array(r["p"])

    def middle(m: str, truth: int, said_faulty: bool) -> tuple[str, float]:
        rows = np.flatnonzero((machine == m) & (faulty == truth) & ((p > 0.5) == said_faulty))
        k = rows[len(rows) // 2]
        return r["clip_id"][k], float(p[k])
    return {"fan06_healthy": middle("06", 0, True), "fan06_failing": middle("06", 1, False), "fan04_failing": middle("04", 1, True)}


def write_audio(folder: Path) -> dict:
    out = {}
    for name, (clip_id, p) in pick_clips().items():
        x, rate = read_wav(audio_path(clip_id))
        x = np.clip(x[:int(CLIP_SECONDS * rate)] * 10 ** (CLIP_GAIN_DB / 20), -1, 1)
        write_wav(folder / f"{name}.wav", x, rate)
        out[name] = {"clip": clip_id, "p": p}
    return out


def write_deck_data(folder: Path) -> None:
    (folder / "audio").mkdir(parents=True, exist_ok=True)
    moons = store.load("moons")
    moons["snapshots"] = [{"step": s["step"], "weights": [round(w, 4) for w in s["weights"]]} for s in moons["snapshots"]]
    snr = store.load("snr")
    data = {"moons": moons, "gradcheck": {k: store.load("gradcheck")[k] for k in ("nudges", "sweep")}, "descent": descent_problem(),
            "snr": {k: snr[k] for k in ("truth", "guess", "mae", "mae_mean")}, "digits": digit_sets(),
            "fan": machine_sets("fan"), "pump": machine_sets("pump"), "features": md.FEATURE_LABELS, "audio": write_audio(folder / "audio")}
    path = folder / "data.js"
    path.write_text("/* Written by ./vl -m p04_gradlab deck-data. Real results, rounded. */\nwindow.P04=" + json.dumps(data, separators=(",", ":")) + ";\n")
    kv("deck data", short_path(path), f"{path.stat().st_size / 1e3:.0f} kB")
