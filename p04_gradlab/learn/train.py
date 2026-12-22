"""The training loop shared by the softmax model and the network.

What it is: mini-batch gradient descent with a fixed seed, a record of every
epoch, and early stopping on held-out examples.

Why it exists in a voice agent: the model that ships is the one from the best
validation epoch, not the last one.
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace

import numpy as np

from p04_gradlab.learn.linreg import Scaler
from p04_gradlab.learn.mlp import Net
from p04_gradlab.learn.softmax import log_softmax, negative_log_likelihood


@dataclass(frozen=True)
class TrainConfig:
    hidden: tuple[int, ...] = ()
    activation: str = "tanh"
    lr: float = 0.1
    l2: float = 1e-3
    batch: int = 64
    epochs: int = 60
    seed: int = 4
    standardize: bool = True
    wrong_slope: bool = False
    zero_grad: bool = True

    def with_(self, **changes) -> "TrainConfig":
        return replace(self, **changes)


@dataclass
class Fitted:
    """A trained model with its scaler and its learning curves."""
    net: Net
    scaler: Scaler | None
    history: list[dict] = field(default_factory=list)
    best_epoch: int = 0

    def scores(self, x: np.ndarray) -> np.ndarray:
        return self.net.scores(self.scaler(x) if self.scaler else x)


def measure(net: Net, x: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    """Loss in nats, and the share of right answers."""
    log_p = log_softmax(net.scores(x))
    return negative_log_likelihood(log_p, y), float(np.mean(log_p.argmax(axis=1) == y))


def one_epoch(net: Net, x: np.ndarray, y: np.ndarray, config: TrainConfig, rng: np.random.Generator,
              running: dict[str, np.ndarray]) -> None:
    order = rng.permutation(len(y))
    for start in range(0, len(y), config.batch):
        rows = order[start:start + config.batch]
        for name, g in net.gradients(x[rows], y[rows], config.l2).items():
            running[name] = g if config.zero_grad else running.get(name, 0.0) + g
            net.params[name] -= config.lr * running[name]


# [S11] train, and keep the weights from the best validation epoch
def fit(x: np.ndarray, y: np.ndarray, config: TrainConfig, n_classes: int, x_val: np.ndarray | None = None,
        y_val: np.ndarray | None = None) -> Fitted:
    scaler = Scaler.fit(x) if config.standardize else None
    if scaler:
        x, x_val = scaler(x), None if x_val is None else scaler(x_val)
    net = Net(x.shape[1], n_classes, config.hidden, config.activation, config.seed, config.wrong_slope)
    fitted, rng = Fitted(net, scaler), np.random.default_rng(config.seed)
    best_loss, best_params, running = np.inf, net.copy_params(), {}
    for epoch in range(1, config.epochs + 1):
        with np.errstate(all="ignore"):       # a diverging run is allowed to reach inf and nan
            one_epoch(net, x, y, config, rng, running)
            loss, acc = measure(net, x, y)
            row = {"epoch": epoch, "train_loss": loss, "train_acc": acc}
            if x_val is not None:
                row["val_loss"], row["val_acc"] = measure(net, x_val, y_val)
        fitted.history.append(row)
        watched = row.get("val_loss", loss)
        if watched < best_loss or x_val is None:
            best_loss, best_params, fitted.best_epoch = watched, net.copy_params(), epoch
    net.params = best_params
    return fitted
