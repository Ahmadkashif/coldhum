"""Autograd, gradient checks, PyTorch parity and calibration maths."""
from __future__ import annotations

import numpy as np
import pytest
import torch

from p04_gradlab.learn import calibrate as cal
from p04_gradlab.learn.autograd import Value
from p04_gradlab.learn.gradcheck import PASS_BELOW, check_parameters, numeric_gradient, relative_error
from p04_gradlab.learn.graphs import compare_with_torch, random_graph
from p04_gradlab.learn.linreg import descend, largest_stable_rate, loss_and_gradient, solve, with_bias
from p04_gradlab.learn.mlp import Net
from p04_gradlab.learn.nn import make_moons, train_moons
from p04_gradlab.learn.softmax import log_softmax, softmax
from p04_gradlab.learn.torch_port import compare, train_side_by_side
from p04_gradlab.learn.train import TrainConfig, fit


def toy(n=40, features=6, classes=4, seed=0):
    rng = np.random.default_rng(seed)
    return rng.normal(size=(n, features)), rng.integers(0, classes, n)


def test_autograd_by_hand():
    a, b = Value(2.0), Value(-3.0)
    out = a * b + a ** 2          # d/da = b + 2a = 1, d/db = a = 2
    out.backward()
    assert (out.data, a.grad, b.grad) == (-2.0, 1.0, 2.0)


def test_a_reused_node_gets_both_gradients():
    a = Value(3.0)
    (a + a).backward()
    assert a.grad == 2.0


def test_gradients_accumulate_until_cleared():
    a = Value(3.0)
    out = a * a
    out.backward()
    out.backward()
    assert a.grad == 12.0


# [V] match PyTorch within 1e-6 on 20 random graphs
@pytest.mark.parametrize("seed", range(20))
def test_autograd_matches_torch(seed):
    value_gap, grad_gap = compare_with_torch(random_graph(seed))
    assert value_gap < 1e-6 and grad_gap < 1e-6


# [S] the scalar network separates the moons
def test_moons_reach_100_percent():
    points, labels = make_moons(60, 0.08, seed=4)
    _, history, _ = train_moons(points, labels, hidden=6, steps=120, lr=1.0, seed=4)
    assert max(h["accuracy"] for h in history) == 1.0


# [V] gradient checks below 1e-6
def test_gradcheck_linear():
    x, _ = toy()
    y, w = x @ np.arange(1.0, 7.0) + 0.3, np.random.default_rng(1).normal(size=6)
    numeric = numeric_gradient(lambda: loss_and_gradient(w, x, y)[0], w)
    assert relative_error(numeric, loss_and_gradient(w, x, y)[1]) < PASS_BELOW


@pytest.mark.parametrize("hidden,activation", [((), "tanh"), ((5,), "tanh"), ((5, 4), "tanh"), ((5,), "relu"), ((5, 4), "relu")])
def test_gradcheck_nets(hidden, activation):
    x, y = toy()
    net = Net(6, 4, hidden, activation, seed=2)
    errors = check_parameters(lambda: net.loss(x, y, 0.01), net.params, net.gradients(x, y, 0.01))
    assert max(errors.values()) < PASS_BELOW, errors


def test_gradcheck_catches_the_planted_bug():
    x, y = toy()
    net = Net(6, 4, (5,), "tanh", seed=2, wrong_slope=True)
    errors = check_parameters(lambda: net.loss(x, y), net.params, net.gradients(x, y))
    assert errors["W0"] > 1e-2 and errors["W1"] < PASS_BELOW      # only the layer below the bug is wrong


# [V] PyTorch loss and gradients within 1e-5
@pytest.mark.parametrize("hidden,activation", [((), "tanh"), ((8,), "tanh"), ((8, 5), "relu")])
def test_torch_parity(hidden, activation):
    x, y = toy()
    assert max(compare(Net(6, 4, hidden, activation, seed=3), x, y, 0.01).values()) < 1e-5


def test_torch_training_stays_in_step_and_the_trap_does_not():
    x, y = toy(120)
    config = TrainConfig(hidden=(8,), epochs=10)
    ours, theirs = train_side_by_side(Net(6, 4, (8,), seed=3), x, y, config)
    assert np.allclose(ours, theirs, atol=1e-9)
    ours, trapped = train_side_by_side(Net(6, 4, (8,), seed=3), x, y, config, trap="probs-as-logits")
    assert trapped[-1] > ours[-1]


def test_descent_reaches_the_solution_and_diverges_past_the_limit():
    x, _ = toy(80)
    a = with_bias(x)
    y = x @ np.arange(1.0, 7.0) + 2 + np.random.default_rng(5).normal(0, 0.5, 80)
    limit = largest_stable_rate(a)
    assert np.abs(descend(a, y, 0.5 * limit, 2000)[0] - solve(a, y)).max() < 1e-3
    assert descend(a, y, 0.95 * limit, 300)[1][-1] < descend(a, y, 0.95 * limit, 300)[1][0]
    losses = descend(a, y, 1.05 * limit, 2000)[1]
    assert losses[-1] > losses[0]


def test_softmax_is_safe_only_with_the_max_removed():
    scores = np.array([[1000.0, 0.0, -1000.0]])
    assert np.isfinite(log_softmax(scores)).all()
    with np.errstate(all="ignore"):
        assert not np.isfinite(log_softmax(scores, subtract_max=False)).all()


def test_fit_keeps_the_best_validation_epoch():
    x, y = toy(200)
    fitted = fit(x[:150], y[:150], TrainConfig(hidden=(32,), epochs=60, l2=0.0, lr=0.5), 4, x[150:], y[150:])
    losses = [h["val_loss"] for h in fitted.history]
    assert fitted.best_epoch == int(np.argmin(losses)) + 1
    assert cal.nll(fitted.scores(x[150:]), y[150:]) == pytest.approx(min(losses))


def test_ece_worked_by_hand():
    confidence = np.array([0.95, 0.95, 0.65, 0.65])      # says 95% and 65%
    correct = np.array([1, 1, 1, 0])                     # was right 100% and 50% of the time
    assert cal.ece(confidence, correct) == pytest.approx((2 * 0.05 + 2 * 0.15) / 4)


def test_temperature_undoes_a_known_overconfidence():
    rng = np.random.default_rng(0)
    honest = rng.normal(0, 1.5, (20000, 5))
    y = np.array([rng.choice(5, p=p) for p in softmax(honest)])
    t = cal.fit_temperature(honest * 3.0, y)
    assert t == pytest.approx(3.0, rel=0.05)
    before, after = cal.top_label(honest * 3, y), cal.top_label(honest * 3, y, t)
    assert cal.ece(*after) < cal.ece(*before)
    assert (before[1] == after[1]).all()                 # accuracy cannot change


def test_temperature_gradient_matches_a_nudge():
    scores, y = np.random.default_rng(1).normal(size=(50, 4)), toy(50)[1]
    log_t = np.array([0.4])
    numeric = numeric_gradient(lambda: cal.nll(scores, y, float(np.exp(log_t[0]))), log_t)
    assert numeric[0] == pytest.approx(cal.temperature_gradient(scores, y, 0.4), rel=1e-6)


# [V] cross-entropy = entropy + KL to 1e-9
@pytest.mark.parametrize("unit", ["nats", "bits"])
def test_cross_entropy_splits_into_entropy_and_kl(unit):
    rng = np.random.default_rng(2)
    p, q = softmax(rng.normal(0, 3, (500, 10))), softmax(rng.normal(0, 3, (500, 10)))
    assert np.abs(cal.cross_entropy(p, q, unit) - cal.entropy(p, unit) - cal.kl(p, q, unit)).max() < 1e-9
    assert (cal.kl(p, q, unit) >= 0).all()
    assert cal.entropy(np.array([0.5, 0.5]), "bits") == pytest.approx(1.0)


def test_prior_shift():
    assert cal.shift_prior(np.array([0.5]), 0.5, 0.01)[0] == pytest.approx(0.01)
    assert cal.shift_prior(np.array([0.7]), 0.25, 0.25)[0] == pytest.approx(0.7)


def test_every_command_parses():
    from p04_gradlab.__main__ import ALL_RUNS, build_parser
    for _, argv in ALL_RUNS:
        assert callable(build_parser().parse_args(argv).run)
