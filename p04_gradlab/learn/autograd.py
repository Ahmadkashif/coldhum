"""A tiny automatic differentiation engine for single numbers.

What it is: `Value` wraps one float and remembers how it was made. Calling
`backward()` on the result walks that history in reverse and gives every input
its gradient: how much the result moves when that input moves a little.

Why it exists in a voice agent: PyTorch does exactly this for millions of
numbers at once. Every speech model in the stack was trained by it.
"""
from __future__ import annotations

import math


class Value:
    """One number, its gradient, and the numbers it was computed from."""

    __slots__ = ("data", "grad", "parents", "op", "_push")

    def __init__(self, data: float, parents: tuple["Value", ...] = (), op: str = "") -> None:
        self.data = float(data)
        self.grad = 0.0
        self.parents = parents
        self.op = op
        self._push = None              # called with this node's gradient; hands it to the parents

    def __repr__(self) -> str:
        return f"Value(data={self.data:.4f}, grad={self.grad:.4f})"

    # [S5] every operation knows its own small derivative
    def __add__(self, other) -> "Value":
        other = as_value(other)
        out = Value(self.data + other.data, (self, other), "+")

        def push(gradient: float) -> None:
            self.grad += gradient
            other.grad += gradient
        out._push = push
        return out

    def __mul__(self, other) -> "Value":
        other = as_value(other)
        out = Value(self.data * other.data, (self, other), "*")

        def push(gradient: float) -> None:
            self.grad += other.data * gradient
            other.grad += self.data * gradient
        out._push = push
        return out

    def __pow__(self, power: float) -> "Value":
        if isinstance(power, Value):
            raise TypeError("the power must be a plain number")
        return self._unary(self.data ** power, power * self.data ** (power - 1), f"**{power}")

    def _unary(self, result: float, slope: float, op: str) -> "Value":
        """An operation with one input: the parent gets slope times our gradient."""
        out = Value(result, (self,), op)

        def push(gradient: float) -> None:
            self.grad += slope * gradient
        out._push = push
        return out

    def exp(self) -> "Value":
        result = math.exp(self.data)
        return self._unary(result, result, "exp")

    def log(self) -> "Value":
        return self._unary(math.log(self.data), 1.0 / self.data, "log")

    def tanh(self) -> "Value":
        result = math.tanh(self.data)
        return self._unary(result, 1.0 - result * result, "tanh")

    def relu(self) -> "Value":
        return self._unary(max(0.0, self.data), 1.0 if self.data > 0 else 0.0, "relu")

    def __neg__(self) -> "Value":
        return self * -1.0

    def __sub__(self, other) -> "Value":
        return self + (-as_value(other))

    def __truediv__(self, other) -> "Value":
        return self * as_value(other) ** -1

    def __rsub__(self, other) -> "Value":
        return as_value(other) - self

    def __rtruediv__(self, other) -> "Value":
        return as_value(other) / self

    __radd__ = __add__
    __rmul__ = __mul__

    # [S5] the chain rule, run once per node, result first
    def backward(self) -> None:
        """Fill in `grad` for every number this one depends on. Gradients add up across calls."""
        order = topological_order(self)
        for node in order:
            if node.parents:           # inner nodes start clean, inputs keep accumulating
                node.grad = 0.0
        self.grad = 1.0
        for node in reversed(order):
            if node.parents:
                node._push(node.grad)


def as_value(x) -> Value:
    return x if isinstance(x, Value) else Value(x)


def topological_order(root: Value) -> list[Value]:
    """Every node after all of its parents. A loop, not recursion, so deep graphs are fine."""
    order, seen, stack = [], set(), [(root, False)]
    while stack:
        node, parents_done = stack.pop()
        if parents_done:
            order.append(node)
        elif id(node) not in seen:
            seen.add(id(node))
            stack.append((node, True))
            stack.extend((p, False) for p in node.parents)
    return order
