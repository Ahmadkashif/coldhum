"""A neural network made of single `Value` numbers, and the two-moons toy task.

What it is: Neuron, Layer and MLP on top of the autograd engine, trained on two
interleaved half circles that no straight line can separate.

Why it exists in a voice agent: it shows the whole training loop with nothing
hidden: predict, measure the error, push gradients back, take a small step.
"""
from __future__ import annotations

import contextlib
import gc
import random

import numpy as np

from p04_gradlab.learn.autograd import Value


class Neuron:
    def __init__(self, n_inputs: int, rng: random.Random, squash: bool) -> None:
        scale = n_inputs ** -0.5       # keeps the sum's spread near 1 whatever the input count
        self.weights = [Value(rng.gauss(0, scale)) for _ in range(n_inputs)]
        self.bias = Value(0.0)
        self.squash = squash

    def __call__(self, inputs) -> Value:
        total = sum((w * x for w, x in zip(self.weights, inputs)), self.bias)
        return total.tanh() if self.squash else total

    def parameters(self) -> list[Value]:
        return [*self.weights, self.bias]


class Layer:
    def __init__(self, n_inputs: int, n_outputs: int, rng: random.Random, squash: bool) -> None:
        self.neurons = [Neuron(n_inputs, rng, squash) for _ in range(n_outputs)]

    def __call__(self, inputs) -> list[Value]:
        return [n(inputs) for n in self.neurons]

    def parameters(self) -> list[Value]:
        return [p for n in self.neurons for p in n.parameters()]


# [S6] layers of neurons; only the last one is left unsquashed
class MLP:
    def __init__(self, sizes: list[int], seed: int) -> None:
        rng = random.Random(seed)
        self.layers = [Layer(a, b, rng, squash=i < len(sizes) - 2) for i, (a, b) in enumerate(zip(sizes, sizes[1:]))]

    def __call__(self, inputs) -> Value:
        for layer in self.layers:
            inputs = layer(inputs)
        return inputs[0]

    def parameters(self) -> list[Value]:
        return [p for layer in self.layers for p in layer.parameters()]


def make_moons(n_points: int, noise: float, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Two interleaved half circles, labelled -1 and +1."""
    rng = np.random.default_rng(seed)
    half = n_points // 2
    top, bottom = np.linspace(0, np.pi, half), np.linspace(0, np.pi, n_points - half)
    points = np.vstack([np.c_[np.cos(top), np.sin(top)], np.c_[1 - np.cos(bottom), 0.5 - np.sin(bottom)]])
    labels = np.r_[-np.ones(half), np.ones(n_points - half)]
    return points + rng.normal(0, noise, points.shape), labels


def hinge_loss(model: MLP, points: np.ndarray, labels: np.ndarray) -> tuple[Value, float]:
    """Loss and accuracy. The loss is zero once every point is on the right side with a margin of 1."""
    scores = [model(p) for p in points.tolist()]
    losses = [(1.0 - y * s).relu() for s, y in zip(scores, labels.tolist())]
    accuracy = float(np.mean([(s.data > 0) == (y > 0) for s, y in zip(scores, labels)]))
    return sum(losses, Value(0.0)) / len(losses), accuracy


@contextlib.contextmanager
def paused_garbage_collector():
    """Our graphs hold no reference loops, so Python frees them at once without the collector."""
    was_on = gc.isenabled()
    gc.disable()
    try:
        yield
    finally:
        if was_on:
            gc.enable()


# [S6] the training loop: predict, measure, push back, step
@paused_garbage_collector()
def train_moons(points: np.ndarray, labels: np.ndarray, hidden: int, steps: int, lr: float, seed: int,
                zero_grad: bool = True, snapshot_every: int = 0, stop_at_perfect: bool = True
                ) -> tuple[MLP, list[dict], list[dict]]:
    """Full-batch gradient descent. Returns the model, the history and the weight snapshots."""
    model = MLP([2, hidden, hidden, 1], seed)
    history, snapshots = [], []
    for step in range(steps + 1):
        if snapshot_every and step % snapshot_every == 0:
            snapshots.append({"step": step, "weights": [p.data for p in model.parameters()]})
        loss, score = hinge_loss(model, points, labels)
        history.append({"step": step, "loss": loss.data, "accuracy": score})
        if step == steps or (stop_at_perfect and score == 1.0 and loss.data < 0.01):
            break
        if zero_grad:
            for p in model.parameters():
                p.grad = 0.0
        loss.backward()
        for p in model.parameters():
            p.data -= lr * p.grad
    return model, history, snapshots
