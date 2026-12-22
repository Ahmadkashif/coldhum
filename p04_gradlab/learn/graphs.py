"""Random calculations, run through our autograd and through PyTorch.

What it is: a seeded recipe that chains random operations, so the same graph
can be built twice and the two sets of gradients compared.

Why it exists in a voice agent: hand-picked examples miss the case you did not
think of. Twenty random graphs with shared inputs find it.
"""
from __future__ import annotations

import random

import torch

from p04_gradlab.learn.autograd import Value

N_INPUTS = 4
DEFAULT_DEPTH = 12
OPS = ("add", "mul", "sub", "div", "tanh", "exp", "log", "relu", "square")


def random_graph(seed: int, depth: int = DEFAULT_DEPTH) -> dict:
    """Inputs plus a list of steps. Each step names an operation and two earlier results."""
    rng = random.Random(seed)
    steps = [(rng.choice(OPS), rng.randrange(N_INPUTS + i), rng.randrange(N_INPUTS + i)) for i in range(depth)]
    return {"inputs": [rng.uniform(-2, 2) for _ in range(N_INPUTS)], "steps": steps}


def apply(op: str, a, b):
    """Works for both kinds of number. Squashing first keeps exp, log and division in range."""
    if op == "add":
        return a + b
    if op == "mul":
        return a * b
    if op == "sub":
        return a - b
    if op == "div":
        return a / (b * b + 1.0)
    if op == "exp":
        return a.tanh().exp()
    if op == "log":
        return (a * a + 1.0).log()
    if op == "square":
        return a.tanh() ** 2
    return getattr(a, op)()


def run(graph: dict, inputs: list):
    """Evaluate the graph. The output adds up every result, so every step matters."""
    results = list(inputs)
    for op, i, j in graph["steps"]:
        results.append(apply(op, results[i], results[j]))
    total = results[0]
    for r in results[1:]:
        total = total + r.tanh()
    return total


# [S1] the same graph, twice
def compare_with_torch(graph: dict) -> tuple[float, float]:
    """Largest gap in the value and in the input gradients."""
    ours = [Value(v) for v in graph["inputs"]]
    theirs = [torch.tensor(v, dtype=torch.float64, requires_grad=True) for v in graph["inputs"]]
    a, b = run(graph, ours), run(graph, theirs)
    a.backward()
    b.backward()
    return abs(a.data - b.item()), max(abs(x.grad - t.grad.item()) for x, t in zip(ours, theirs))
