"""The guided demo: a machine goes in, a probability comes out. Can you trust it?

What it is: eight short steps, from one gradient to the verdict on the customer
task.

    ./vl -m p04_gradlab demo
    ./vl -m p04_gradlab demo --no-pause --no-play
    ./vl -m p04_gradlab demo --prior 0.01        faults are rarer in the field

Why it exists in a voice agent: every "act or ask again" decision rests on a
probability. This shows what it takes to believe one.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from p01_phoneline.console import kv, print_table
from p01_phoneline.demo import Stepper
from p02_features.mimii import read_manifest
from p04_gradlab import commands, store
from p04_gradlab.learn.calibrate import reliability, shift_prior
from p04_gradlab.learn.softmax import log_softmax, negative_log_likelihood
from p04_gradlab.machine import data as md
from p04_gradlab.machine.evaluate import Job, run_job

N_STEPS = 8
N_CLIPS = 8
BAR_WIDTH = 30
REVERSED_FAN = "06"        # healthy and failing come out the wrong way round
TRAINED_RATE = 100 / 350   # failing share among the scored clips of every fan


def bar(share: float) -> str:
    return "#" * round(share * BAR_WIDTH)


def text_reliability(p: np.ndarray, faulty: np.ndarray, n_bins: int = 5) -> None:
    """The reliability diagram in plain text: what was said against what was true."""
    for b in reliability(p, faulty, n_bins):
        print(f"  said {100 * b.confidence:3.0f}%  {bar(b.confidence)}")
        print(f"  true {100 * b.accuracy:3.0f}%  {bar(b.accuracy)}   ({b.count} clips)")


def audio_path(clip_id: str, kind: str = "fan") -> Path:
    return next(r["path"] for r in read_manifest(kind) if r["clip"].removesuffix(".wav") == clip_id)


def step_problem(step: Stepper) -> None:
    step.start("The customer's problem",
               "A refrigeration contractor wants an early warning before a compressor fails.\n"
               "There is no public recording of failing compressors, so this uses factory FANS\n"
               "from the MIMII set. That is the weakest customer match in the portfolio, and the\n"
               "usual fix in this trade is temperature and pressure sensors, not a microphone.")


def step_gradient(step: Stepper) -> None:
    step.start("How a model learns: one neuron, one error",
               "Read down for the calculation. The gradient says how fast the loss changes when\n"
               "that number changes. Training moves each weight a little against its gradient.")
    print_table(["number", "value", "gradient"], [(k, f"{v.data:.4f}", f"{v.grad:.4f}") for k, v in commands.tiny_graph().items()])


def step_softmax(step: Stepper) -> None:
    step.start("Scores become probabilities",
               "Two classes, healthy and failing. The truth is failing. The gradient on the\n"
               "scores is just: probability minus truth.")
    scores, truth = np.array([[1.0, 0.0]]), np.array([1])
    for number in range(3):
        log_p = log_softmax(scores)
        p = np.exp(log_p)[0]
        gradient = p - np.array([0.0, 1.0])
        print(f"  step {number}: healthy {p[0]:.3f}, failing {p[1]:.3f}, loss {negative_log_likelihood(log_p, truth):.3f}, "
              f"gradient [{gradient[0]:+.3f}, {gradient[1]:+.3f}]")
        scores = scores - 1.0 * gradient


def step_new_fan(step: Stepper, r: dict) -> None:
    step.start(f"Eight clips from fan {REVERSED_FAN}, which the model has never met",
               "It trained on the other three fans, on all 78 sound numbers. Which are failing?")
    machine, p, faulty = np.array(r["machine"]), np.array(r["p"]), np.array(r["faulty"])
    rng, rows = np.random.default_rng(1), []
    for value in (0, 1):
        rows += list(rng.choice(np.flatnonzero((machine == REVERSED_FAN) & (faulty == value)), N_CLIPS // 2, replace=False))
    print_table(["clip", "really", "chance of failing", "verdict"],
                [(i + 1, "FAILING" if faulty[k] else "healthy", f"{100 * p[k]:.1f}%",
                  "right" if (p[k] > 0.5) == bool(faulty[k]) else "WRONG") for i, k in enumerate(rows)])
    step.listen("healthy fan, clip 1", audio_path(r["clip_id"][rows[0]]))
    step.listen("failing fan, clip 5", audio_path(r["clip_id"][rows[N_CLIPS // 2]]))


def step_reliability(step: Stepper, r: dict) -> None:
    step.start("What did its probabilities really mean?",
               "All four fans, each scored by a model that never met it. If the model were honest,\n"
               "both bars of each pair would be the same length.")
    text_reliability(np.array(r["p"]), np.array(r["faulty"]))
    kv("average gap (ECE), averaged per fan", f"{r['mean']['ece']:.3f}")


def step_temperature(step: Stepper, r: dict) -> None:
    step.start("Temperature: one dial that softens every answer",
               "Fitted on training fans the model had also not met, so it learns how wrong the\n"
               "model gets on new fans. It can only move every answer towards 50%. It can't change\n"
               "which clip looks worse, so a reversed order stays reversed.")
    rows = [(m, f"{r['settings'][i]['t_machines']:.0f}", f"{v['ece']:.2f}", f"{v['ece_t']:.2f}", f"{v['auc']:.2f}", f"{v['auc']:.2f}")
            for i, (m, v) in enumerate(r["machines"].items())]
    print_table(["fan", "temperature", "ECE before", "ECE after", "AUC before", "AUC after"], rows)
    print(f"Fan {REVERSED_FAN} has an AUC near 0: healthy clips score as worse than failing ones. No dial fixes that.")


def step_prior(step: Stepper, prior: float) -> None:
    step.start("One in four was our choice, not the real world",
               "We picked 100 failing clips for every 250 healthy ones we score. Faults in the field\n"
               f"are rarer. If {100 * prior:g}% of machines were failing, the same evidence would mean:")
    p = np.array([0.5, 0.9, 0.99])
    print_table(["model says", "restated"], [(f"{100 * a:.0f}%", f"{100 * b:.1f}%") for a, b in zip(p, shift_prior(p, TRAINED_RATE, prior))])
    print(f"The {100 * prior:g}% is an assumption. Change it with --prior.")


def step_verdict(step: Stepper) -> None:
    step.start("The verdict",
               "The first row is the headline. AUC is the chance that a failing clip scores above a\n"
               "healthy one: 0.5 is guessing, 1.0 is perfect.")
    for kind in ("fan", "pump"):
        try:
            results = store.load_machine(f"machine_{kind}")
        except FileNotFoundError:
            print(f"(no {kind} results saved)")
            continue
        rows = []
        for protocol in md.PROTOCOLS:
            for features in ("all", "level", "level+shape"):
                m = store.pick(results, protocol=protocol, features=features, model="softmax")["mean"]
                rows.append((md.PROTOCOL_LABELS[protocol], md.FEATURE_LABELS[features], f"{100 * m['accuracy']:.0f}", f"{m['auc']:.2f}",
                             f"{m['ece']:.2f}"))
        print(f"\n{kind}s, average of four machines (always saying healthy is right {100 * m['always_healthy']:.0f}% of the time)")
        print_table(["tested on", "features", "right %", "AUC", "ECE"], rows)


def run_demo(args) -> None:
    step = Stepper(pause=not args.no_pause, play=not args.no_play, total=N_STEPS)
    step_problem(step)
    step.wait()
    step_gradient(step)
    step.wait()
    step_softmax(step)
    step.wait()
    r = run_job(Job(protocol="unseen", features="all", model="softmax"))      # trained live, about 5 s
    for show in (step_new_fan, step_reliability, step_temperature):
        show(step, r)
        step.wait()
    step_prior(step, args.prior)
    step.wait()
    step_verdict(step)
