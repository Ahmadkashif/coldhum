"""Nine mistakes, each planted on purpose, each with its symptom.

What it is: one function per fault. Each runs the right version and the broken
version and returns the two numbers that give the mistake away.

Why it exists in a voice agent: most training bugs do not crash. You find them
by knowing what each one looks like.
"""
from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

from p04_gradlab import DEFAULT_SEED, data_digits, data_snr
from p04_gradlab.learn.gradcheck import check_parameters
from p04_gradlab.learn.linreg import Scaler, descend, largest_stable_rate, with_bias
from p04_gradlab.learn.mlp import Net
from p04_gradlab.learn.softmax import log_softmax
from p04_gradlab.learn.torch_port import train_side_by_side
from p04_gradlab.learn.train import TrainConfig, fit
from p04_gradlab.machine.evaluate import Job, run_job

PROBE_STEPS = 200


@dataclass
class Symptom:
    fault: str
    measured: str
    right: float
    broken: float
    lesson: str


def _snr_design(standardize: bool) -> tuple[np.ndarray, np.ndarray]:
    x, y = data_snr.load("dev")
    return with_bias(Scaler.fit(x)(x) if standardize else x), y


def lr_too_high() -> Symptom:
    a, y = _snr_design(True)
    limit = largest_stable_rate(a)
    good, bad = (descend(a, y, f * limit, PROBE_STEPS)[1][-1] for f in (0.5, 1.1))
    return Symptom("lr-too-high", "SNR loss after 200 steps", good, bad, "past 2 / curvature every step overshoots")


def no_standardize() -> Symptom:
    losses = []
    for standardize in (True, False):
        a, y = _snr_design(standardize)
        losses.append(descend(a, y, 0.5 * largest_stable_rate(a), PROBE_STEPS)[1][-1])
    return Symptom("no-standardize", "SNR loss after 200 steps", *losses, "one steep direction forces tiny steps everywhere")


def no_max_subtract() -> Symptom:
    scores = np.array([[1000.0, 990.0]])
    with np.errstate(all="ignore"):
        values = [float(log_softmax(scores, subtract_max=s)[0, 0]) for s in (True, False)]
    return Symptom("no-max-subtract", "log-probability of a sure answer", *values, "exp(1000) overflows, then inf / inf")


def _digits(config: TrainConfig) -> float:
    s = data_digits.official()
    fitted = fit(s.x, s.y, config, data_digits.N_DIGITS)
    return float(np.mean(fitted.scores(s.x_val).argmax(axis=1) == s.y_val))


def no_zero_grad() -> Symptom:
    config = TrainConfig(hidden=(32,), epochs=10)
    return Symptom("no-zero-grad", "digit accuracy, validation", _digits(config), _digits(replace(config, zero_grad=False)),
                   "old gradients pile up, so the steps grow without limit")


def wrong_tanh_grad() -> Symptom:
    rng = np.random.default_rng(DEFAULT_SEED)
    x, y, errors = rng.normal(size=(30, 8)), rng.integers(0, 4, 30), []
    for wrong in (False, True):
        net = Net(8, 4, (6,), "tanh", DEFAULT_SEED, wrong)
        errors.append(check_parameters(lambda: net.loss(x, y), net.params, net.gradients(x, y))["W0"])
    return Symptom("wrong-tanh-grad", "gradient check error, first layer", *errors, "training still runs; only the check sees it")


def wrong_tanh_accuracy() -> tuple[float, float]:
    """Digit accuracy with and without the wrong slope: the bug hides."""
    config = TrainConfig(hidden=(32,), epochs=10)
    return _digits(config), _digits(replace(config, wrong_slope=True))


def probs_as_logits() -> Symptom:
    s = data_digits.official()
    x, config = Scaler.fit(s.x)(s.x), TrainConfig(hidden=(32,), epochs=10)
    curves = train_side_by_side(Net(x.shape[1], 10, (32,), "tanh", DEFAULT_SEED), x, s.y, config, "probs-as-logits")
    return Symptom("probs-as-logits", "digit training loss after 10 epochs", curves[0][-1], curves[1][-1],
                   "softmax applied twice flattens the gradient")


def _machine_pair(fault: str, job: Job, metric: str) -> tuple[float, float]:
    return tuple(run_job(replace(job, inject=i))["mean"][metric] for i in ("none", fault))


def random_split() -> Symptom:
    pair = _machine_pair("random-split", Job(protocol="known", features="shape"), "auc")
    return Symptom("random-split", "fan AUC, known machines, level removed", *pair, "expected to look better; here it does not show at all")


def gain() -> Symptom:
    pair = _machine_pair("gain", Job(protocol="unseen-ref", features="level"), "accuracy")
    return Symptom("gain", "fan accuracy, loudness only, microphone +12 dB", *pair, "a loudness meter calls every clip failing")


def shuffled_labels() -> Symptom:
    pair = _machine_pair("shuffled-labels", Job(protocol="known", features="all"), "auc")
    return Symptom("shuffled-labels", "fan AUC, known machines", *pair, "nothing to learn, so the score must be near 0.5")


FAULTS = {"lr-too-high": lr_too_high, "no-standardize": no_standardize, "no-max-subtract": no_max_subtract,
          "no-zero-grad": no_zero_grad, "wrong-tanh-grad": wrong_tanh_grad, "probs-as-logits": probs_as_logits,
          "random-split": random_split, "gain": gain, "shuffled-labels": shuffled_labels}
