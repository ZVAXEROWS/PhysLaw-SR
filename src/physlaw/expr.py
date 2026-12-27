"""Immutable expression trees in one variable."""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from functools import cached_property

import numpy as np

ARITY = {"add": 2, "sub": 2, "mul": 2, "div": 2, "pow": 2, "exp": 1, "log": 1}

_FUNCS = {
    "add": np.add,
    "sub": np.subtract,
    "mul": np.multiply,
    "div": np.divide,
    "pow": np.power,
    "exp": np.exp,
    "log": np.log,
}
_INFIX = {"add": "+", "sub": "-", "mul": "*", "div": "/", "pow": "**"}


@dataclass(frozen=True)
class Node:
    op: str
    children: tuple[Node, ...] = ()
    value: float | None = None

    @cached_property
    def size(self) -> int:
        return 1 + sum(c.size for c in self.children)


X = Node("x")


def const(v: float) -> Node:
    return Node("const", (), float(v))


def node(op: str, *children: Node) -> Node:
    if ARITY.get(op) != len(children):
        raise ValueError(f"{op!r} does not take {len(children)} argument(s)")
    return Node(op, children)


def evaluate(e: Node, x: np.ndarray) -> np.ndarray:
    """Values at x. Invalid domains give NaN or inf, never a warning."""
    x = np.asarray(x, dtype=float)
    with np.errstate(all="ignore"):
        return np.broadcast_to(_eval(e, x), x.shape)


def _eval(e: Node, x: np.ndarray):
    if e.op == "x":
        return x
    if e.op == "const":
        return np.float64(e.value)
    return _FUNCS[e.op](*(_eval(c, x) for c in e.children))


def jet(e: Node, x: np.ndarray, order: int) -> tuple[np.ndarray, ...]:
    """Exact values of f and f', and of f'' when order is 2. Invalid points give NaN or inf."""
    x = np.asarray(x, dtype=float)
    with np.errstate(all="ignore"):
        return tuple(np.broadcast_to(v, x.shape).astype(float) for v in _jet(e, x)[: order + 1])


def _jet(e: Node, x: np.ndarray):
    if e.op == "x":
        return x, 1.0, 0.0
    if e.op == "const":
        return np.float64(e.value), 0.0, 0.0
    a, a1, a2 = _jet(e.children[0], x)
    if e.op == "exp":
        f = np.exp(a)
        return f, f * a1, f * (a2 + a1 * a1)
    if e.op == "log":
        r = a1 / a
        return np.log(a), r, a2 / a - r * r
    b, b1, b2 = _jet(e.children[1], x)
    if e.op == "add":
        return a + b, a1 + b1, a2 + b2
    if e.op == "sub":
        return a - b, a1 - b1, a2 - b2
    if e.op == "mul":
        return a * b, a1 * b + a * b1, a2 * b + 2 * a1 * b1 + a * b2
    if e.op == "div":
        f = a / b
        f1 = (a1 - f * b1) / b
        return f, f1, (a2 - 2 * f1 * b1 - f * b2) / b
    f = np.power(a, b)
    if not _has_x(e.children[1]):  # also right for a base that is not positive
        slope = b * np.power(a, b - 1) if b != 0 else 0.0
        bend = b * (b - 1) * np.power(a, b - 2) if b * (b - 1) != 0 else 0.0
        return f, slope * a1, bend * a1 * a1 + slope * a2
    log, r = np.log(a), a1 / a
    g1 = b1 * log + b * r
    g2 = b2 * log + 2 * b1 * r + b * (a2 / a - r * r)
    return f, f * g1, f * (g2 + g1 * g1)


def _has_x(e: Node) -> bool:
    return e.op == "x" or any(_has_x(c) for c in e.children)


def get_constants(e: Node) -> np.ndarray:
    return np.array(list(_constants(e)), dtype=float)


def _constants(e: Node) -> Iterator[float]:
    if e.op == "const":
        yield e.value
    for c in e.children:
        yield from _constants(c)


def set_constants(e: Node, values: Sequence[float]) -> Node:
    it = iter(values)

    def rebuild(n: Node) -> Node:
        if n.op == "const":
            return const(next(it))
        if not n.children:
            return n
        return Node(n.op, tuple(rebuild(c) for c in n.children))

    return rebuild(e)


def to_text(e: Node, fmt=lambda v: f"{v:.6g}") -> str:
    if e.op == "x":
        return "x"
    if e.op == "const":
        return fmt(e.value)
    args = [to_text(c, fmt) for c in e.children]
    if e.op in _INFIX:
        return f"({args[0]} {_INFIX[e.op]} {args[1]})"
    return f"{e.op}({args[0]})"


def skeleton(e: Node) -> str:
    return to_text(e, lambda _: "C")
