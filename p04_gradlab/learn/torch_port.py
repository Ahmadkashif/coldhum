"""The same models in PyTorch, to prove the hand-written gradients.

What it is: copy the NumPy weights into `nn.Linear` layers, run one batch, and
compare the loss and every gradient. Then train both the same way.

Why it exists in a voice agent: real systems use PyTorch. Matching it number
for number is what makes the from-scratch version worth trusting.
"""
from __future__ import annotations

import numpy as np
import torch
from torch import nn

from p04_gradlab.learn.mlp import Net
from p04_gradlab.learn.softmax import log_softmax, negative_log_likelihood
from p04_gradlab.learn.train import TrainConfig

TRAPS = ("none", "probs-as-logits")


def build(net: Net) -> nn.Sequential:
    """The same network, with the same weights. PyTorch stores each weight matrix transposed."""
    layers: list[nn.Module] = []
    for i in range(net.n_layers):
        w, b = net.params[f"W{i}"], net.params[f"b{i}"]
        linear = nn.Linear(*w.shape, dtype=torch.float64)
        with torch.no_grad():
            linear.weight.copy_(torch.tensor(w.T))
            linear.bias.copy_(torch.tensor(b))
        layers.append(linear)
        if i < net.n_layers - 1:
            layers.append(nn.Tanh() if net.activation == "tanh" else nn.ReLU())
    return nn.Sequential(*layers)


def linears(model: nn.Sequential) -> list[nn.Linear]:
    return [m for m in model if isinstance(m, nn.Linear)]


def torch_loss(model: nn.Sequential, x: torch.Tensor, y: torch.Tensor, l2: float, trap: str = "none") -> torch.Tensor:
    """cross_entropy wants raw scores. Feeding it probabilities applies softmax twice."""
    scores = model(x)
    if trap == "probs-as-logits":
        scores = scores.softmax(dim=1)
    return nn.functional.cross_entropy(scores, y) + 0.5 * l2 * sum((m.weight ** 2).sum() for m in linears(model))


# [S12] one batch, two implementations
def compare(net: Net, x: np.ndarray, y: np.ndarray, l2: float = 0.0, trap: str = "none") -> dict[str, float]:
    """Largest absolute difference in the loss and in each gradient."""
    model = build(net)
    loss = torch_loss(model, torch.tensor(x), torch.tensor(y), l2, trap)
    loss.backward()
    gaps = {"loss": abs(net.loss(x, y, l2) - loss.item())}
    ours = net.gradients(x, y, l2)
    for i, m in enumerate(linears(model)):
        gaps[f"W{i}"] = float(np.abs(ours[f"W{i}"] - m.weight.grad.numpy().T).max())
        gaps[f"b{i}"] = float(np.abs(ours[f"b{i}"] - m.bias.grad.numpy()).max())
    return gaps


def train_side_by_side(net: Net, x: np.ndarray, y: np.ndarray, config: TrainConfig, trap: str = "none"
                       ) -> tuple[list[float], list[float]]:
    """Same start, same batches, same steps. Returns both curves of plain cross-entropy per epoch."""
    model = build(net)
    optimiser = torch.optim.SGD(model.parameters(), lr=config.lr)
    xt, yt, rng = torch.tensor(x), torch.tensor(y), np.random.default_rng(config.seed)
    ours, theirs = [], []
    for _ in range(config.epochs):
        order = rng.permutation(len(y))
        for start in range(0, len(y), config.batch):
            rows = order[start:start + config.batch]
            for name, g in net.gradients(x[rows], y[rows], config.l2).items():
                net.params[name] -= config.lr * g
            optimiser.zero_grad()
            torch_loss(model, xt[rows], yt[rows], config.l2, trap).backward()
            optimiser.step()
        ours.append(negative_log_likelihood(log_softmax(net.scores(x)), y))
        with torch.no_grad():
            theirs.append(float(nn.functional.cross_entropy(model(xt), yt)))
    return ours, theirs
