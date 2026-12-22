"""A neural network in NumPy with every gradient written by hand.

What it is: `Net` holds 0, 1 or 2 hidden layers. With none it is softmax
regression. `forward` keeps what `backward` needs, and `backward` walks the
layers in reverse.

Why it exists in a voice agent: this is what `loss.backward()` does in PyTorch.
Once you have written it, shape errors and dead layers stop being mysterious.
"""
from __future__ import annotations

import numpy as np

from p04_gradlab.learn.softmax import log_softmax, negative_log_likelihood, score_gradient

ACTIVATIONS = ("tanh", "relu")


def activate(z: np.ndarray, kind: str) -> np.ndarray:
    return np.tanh(z) if kind == "tanh" else np.maximum(z, 0.0)


def activation_slope(z: np.ndarray, h: np.ndarray, kind: str, wrong: bool = False) -> np.ndarray:
    """Slope of the activation. `wrong` is a planted bug: 1 - h instead of 1 - h squared."""
    if kind == "relu":
        return (z > 0).astype(z.dtype)
    return 1.0 - h if wrong else 1.0 - h * h


class Net:
    """Weights W0, b0, W1, b1, ... for inputs -> hidden layers -> class scores."""

    def __init__(self, n_inputs: int, n_classes: int, hidden: tuple[int, ...] = (), activation: str = "tanh",
                 seed: int = 0, wrong_slope: bool = False) -> None:
        if activation not in ACTIVATIONS:
            raise ValueError(f"activation must be one of {ACTIVATIONS}")
        rng = np.random.default_rng(seed)
        sizes = [n_inputs, *hidden, n_classes]
        self.n_layers, self.activation, self.wrong_slope = len(sizes) - 1, activation, wrong_slope
        gain = 2.0 if activation == "relu" else 1.0
        self.params: dict[str, np.ndarray] = {}
        for i, (a, b) in enumerate(zip(sizes, sizes[1:])):
            scale = np.sqrt(gain / a) if hidden else 0.0      # softmax regression may start at zero
            self.params[f"W{i}"] = rng.normal(0, 1, (a, b)) * scale
            self.params[f"b{i}"] = np.zeros(b)

    def forward(self, x: np.ndarray) -> tuple[np.ndarray, list[tuple[np.ndarray, np.ndarray]]]:
        """Class scores, plus each layer's (input, weighted sum) for the way back."""
        kept, h = [], x
        for i in range(self.n_layers):
            z = h @ self.params[f"W{i}"] + self.params[f"b{i}"]
            kept.append((h, z))
            h = activate(z, self.activation) if i < self.n_layers - 1 else z
        return h, kept

    def scores(self, x: np.ndarray) -> np.ndarray:
        return self.forward(x)[0]

    def loss(self, x: np.ndarray, y: np.ndarray, l2: float = 0.0) -> float:
        weights = sum(float(np.sum(self.params[f"W{i}"] ** 2)) for i in range(self.n_layers))
        return negative_log_likelihood(log_softmax(self.scores(x)), y) + 0.5 * l2 * weights

    # [S15] backprop by hand: the error arrives, is shared out, and moves one layer down
    def gradients(self, x: np.ndarray, y: np.ndarray, l2: float = 0.0) -> dict[str, np.ndarray]:
        scores, kept = self.forward(x)
        error = score_gradient(log_softmax(scores), y)               # (n, classes)
        grads = {}
        for i in reversed(range(self.n_layers)):
            h, _ = kept[i]
            grads[f"W{i}"] = h.T @ error + l2 * self.params[f"W{i}"]  # same shape as W
            grads[f"b{i}"] = error.sum(axis=0)
            if i > 0:                                                 # h came out of layer i - 1
                slope = activation_slope(kept[i - 1][1], h, self.activation, self.wrong_slope)
                error = (error @ self.params[f"W{i}"].T) * slope
        return grads

    def copy_params(self) -> dict[str, np.ndarray]:
        return {k: v.copy() for k, v in self.params.items()}
