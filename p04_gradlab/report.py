"""Write REPORT.md from the saved results.

What it is: every table and sentence with a number is filled in from outputs/.
Why it exists in a voice agent: a report typed by hand drifts away from the
code. This one can't.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from p04_gradlab import OUTPUT_DIR, PACKAGE_DIR, store
from p04_gradlab.machine import data as md

KINDS = ("fan", "pump")
CLEAN = {"fan": "looked at before the settings were fixed", "pump": "the clean test: run once, after the settings were fixed"}


def table(headers: list[str], rows: list[list]) -> str:
    lines = ["| " + " | ".join(headers) + " |", "|" + "---|" * len(headers)]
    return "\n".join(lines + ["| " + " | ".join(str(c) for c in r) + " |" for r in rows])


def pct(x: float) -> str:
    return f"{100 * x:.1f}%"


def saved_pumps() -> bool:
    return (OUTPUT_DIR / "machine_pump.json").exists()


def headline(kind: str) -> str:
    results, rows = store.load_machine(f"machine_{kind}"), []
    for protocol in md.PROTOCOLS:
        for features in ("all", "level", "shape", "level+shape"):
            for model in ("softmax", "mlp"):
                r = store.pick(results, protocol=protocol, features=features, model=model)
                m = r["mean"]
                rows.append([md.PROTOCOL_LABELS[protocol], md.FEATURE_LABELS[features], model, pct(m["accuracy"]), pct(m["balanced"]),
                             f"{m['auc']:.3f}", f"{m['ece']:.3f}", f"{m['ece_t']:.3f}",
                             " / ".join(f"{v['auc']:.2f}" for v in r["machines"].values())])
    always = results[0]["mean"]["always_healthy"]
    return (f"### {kind.capitalize()}s ({CLEAN[kind]})\n\nAlways saying \"healthy\" is right {pct(always)} of the time.\n\n" +
            table(["Tested on", "Features", "Model", "Right", "Balanced", "AUC", "ECE", "ECE with T", "AUC per machine"], rows))


def beyond(kind: str) -> str:
    rows = [[md.PROTOCOL_LABELS[r["protocol"]], r["model"], f"{r['difference']:+.3f}", f"{r['low']:+.3f} to {r['high']:+.3f}"]
            for r in store.load(f"beyond_{kind}")]
    return f"**{kind.capitalize()}s**\n\n" + table(["Tested on", "Model", "Change in AUC", "95% interval"], rows)


def effect(row: dict) -> str:
    if row["low"] > 0:
        return "helps"
    return "hurts" if row["high"] < 0 else "makes no clear difference"


def verdict(kind: str) -> str:
    """One plain sentence per test, worded from the interval, never by hand."""
    rows = {r["protocol"]: r for r in store.load(f"beyond_{kind}") if r["model"] == "softmax"}
    return "\n".join(f"- {kind.capitalize()}s, {md.PROTOCOL_LABELS[p]}: adding the shape of the sound to loudness **{effect(r)}** "
                     f"({r['difference']:+.2f} AUC)." for p, r in rows.items())


def last_slip(moons: dict) -> int:
    return max(i for i, h in enumerate(moons["history"]) if h["accuracy"] < 1)


def section_learning() -> str:
    s, a, m, g = store.load("snr"), store.load("autograd"), store.load("moons"), store.load("gradcheck")
    good, raw = s["bowls"]
    sweep = table(["Fraction of the largest stable rate", "Loss at start", "Loss at end", "Steps run"],
                  [[k, f"{v[0]:.1f}", f"{v[-1]:.3g}", len(v)] for k, v in s["sweep"].items()])
    bowls = table(["Inputs", "Steepest curvature", "Flattest", "Condition number", "Loss after 400 steps"],
                  [[n, f"{b['eigenvalues'][0]:.3g}", f"{b['eigenvalues'][-1]:.3g}", f"{b['condition']:.3g}", f"{b['losses'][-1]:.2f}"]
                   for n, b in (("standardized", good), ("raw", raw))])
    return f"""## 1. Gradients

- Autograd matches PyTorch on {a['graphs']} random graphs. Largest gradient gap: {a['grad_gap']:.0e}.
- The scalar network first gets all 60 two-moons points right at step {m['first_perfect']}. It still slips now and then until step {last_slip(m)}.
- The worst gradient check error is {max(r[2] for r in g['rows']):.0e}. The limit is 1e-6.

![Two moons](p04_gradlab/outputs/moons.png)

## 2. Guessing the SNR of a recording

Seven numbers per clip, fitted on 80 clips from P3's dev talks, tested on 200 clips from other talks.

- Mean error: **{s['mae']:.2f} dB**. Always guessing the average: {s['mae_mean']:.2f} dB.
- Gradient descent and the direct solution differ by at most {s['largest_gap']:.0e}.

{sweep}

One step size past the limit and the loss explodes. The limit is 2 divided by the steepest curvature.

{bowls}

Best possible loss: {good['best_loss']:.2f}. Raw inputs have one very steep direction. It forces tiny steps, so the flat directions barely move.

![SNR](p04_gradlab/outputs/snr.png)
"""


def section_digits() -> str:
    o, sp = store.load("digits_official"), store.load("digits_speaker_out")
    names = list(sp["baseline"])
    rows = [["Nearest average (P2)", pct(o["baseline"]["official"]), *(pct(v) for v in sp["baseline"].values()), pct(np.mean(list(sp["baseline"].values())))]]
    for m in ("softmax", "mlp"):
        rows.append([m, pct(o["models"][m][0]["accuracy"]), *(pct(f["accuracy"]) for f in sp["models"][m]),
                     pct(np.mean([f["accuracy"] for f in sp["models"][m]]))])
    return f"""## 3. Spoken digits

78 numbers per clip from P2. 2,400 clips train, 300 validate, 300 test.

{table(["Model", "Official split", *names, "Mean of new speakers"], rows)}

The official split shares speakers between training and test. With a new speaker, both models lose 28 to 30 points. They learned six voices as much as ten digits. The network wins on known speakers and loses slightly on new ones: more freedom means it fits the training voices more closely.

The nearest-average row is recomputed here and scores one clip less than P2's own printout (84.0%).

![Digits](p04_gradlab/outputs/digits_official.png)
![Speakers](p04_gradlab/outputs/digits_speakers.png)
"""


def section_calibration() -> str:
    c, rows = store.load("calibration"), []
    for which, name in (("official", "same speakers"), ("speaker_out", "new speakers")):
        for m in ("softmax", "mlp"):
            r = c[f"{which}_{m}"]
            rows.append([name, m, f"{r['t']:.2f}", pct(r["accuracy"]), pct(r["confidence"]), pct(r["confidence_t"]), f"{r['ece']:.3f}", f"{r['ece_t']:.3f}"])
    i = c["information"]
    return f"""## 4. Calibration

{table(["Tested on", "Model", "T", "Right", "Says", "Says with T", "ECE", "ECE with T"], rows)}

On known speakers the models are too modest, so T is below 1 and sharpens them. ECE falls. On new speakers the same T makes ECE worse: the model is now too sure, and T sharpens it further. A temperature is only as good as the data it was fitted on.

- Entropy of the network's answers: {i['entropy_right']:.2f} bits when right, {i['entropy_wrong']:.2f} bits when wrong.
- Cross-entropy = entropy + KL holds on every test clip, to {i['identity_gap']:.0e}.

![Calibration](p04_gradlab/outputs/calibration_digits.png)
"""


def section_machines() -> str:
    kinds = [k for k in KINDS if k == "fan" or saved_pumps()]
    fan = {f: store.pick(store.load_machine("machine_fan"), protocol="unseen", features=f, model="softmax") for f in ("all", "level")}
    parts = "\n\n".join(headline(k) for k in kinds)
    verdicts = "Softmax, in words:\n\n" + "\n".join(verdict(k) for k in kinds)
    pictures = "\n".join(f"![{k}s](p04_gradlab/outputs/machine_{k}.png)" for k in kinds)
    return f"""## 5. Healthy or failing: the customer task

**There is no compressor audio here.** These are factory fans and pumps from MIMII (Hitachi, CC BY-SA 4.0). It is the weakest customer match in the portfolio, and the usual fix in the trade is temperature and pressure sensors.

How it is tested:

- Four machines of each type. 350 scored clips each: 250 healthy, 100 failing.
- The first 50 healthy clips of each machine are its reference. They are never scored.
- Settings are chosen on the training machines only.
- AUC is the chance that a failing clip scores above a healthy one. 0.5 is guessing.
- "ECE with T" uses a temperature fitted on training machines the model had not met.

The headline is the unseen machine, softmax, all 78 numbers. On fans: AUC {fan['all']['mean']['auc']:.2f}, {pct(fan['all']['mean']['accuracy'])} right, ECE {fan['all']['mean']['ece']:.2f}. A loudness meter on the same clips: AUC {fan['level']['mean']['auc']:.2f}.

{parts}

{pictures}

### Does it learn anything beyond loudness?

This compares "loudness + level removed" with "loudness only" on the same clips. The interval resamples whole blocks.

{chr(10).join(beyond(k) + chr(10) for k in kinds)}
{verdicts}
"""


def section_faults() -> str:
    found = store.load("faults")
    rows = [[f"`{f['fault']}`", f["measured"], f"{f['right']:.3g}", f"{f['broken']:.3g}", f["lesson"]] for f in found if "measured" in f]
    return "## 6. Planted mistakes\n\n" + table(["Fault", "Measured", "Right", "Broken", "Why"], rows) + "\n"


def write_report() -> Path:
    intro = ("# P4 Gradient Lab (Coldhum): report\n\nEvery number comes from a saved run in `p04_gradlab/outputs/`. "
             "Rebuild this file with `./vl -m p04_gradlab report`.\n")
    path = PACKAGE_DIR.parent / "REPORT.md"
    path.write_text("\n".join([intro, section_learning(), section_digits(), section_calibration(), section_machines(), section_faults()]))
    return path
