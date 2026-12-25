"""The five hypotheses: starting trees for each, and a population built around one."""

import numpy as np

from physlaw.expr import ARITY, Node, X, const, node, skeleton
from physlaw.population import CONSTANT_RANGE, Population, random_tree, replace, subtrees

FAMILIES = ("exponential", "power", "logarithmic", "polynomial", "logistic")

LIKELY, RARE = 10, 1  # the ratio from phase 2
_ARITHMETIC = {"add", "sub", "mul", "div"}
_SPECIAL = {
    "exponential": {"exp"},
    "power": {"pow"},
    "logarithmic": {"log"},
    "polynomial": set(),
    "logistic": {"exp"},
}


def core(family: str, rng: np.random.Generator) -> Node:
    """The smallest tree that shows the family's shape."""

    def c() -> Node:
        return const(rng.uniform(-CONSTANT_RANGE, CONSTANT_RANGE))

    def exponential() -> Node:
        return node("exp", node("mul", c(), X))

    match family:
        case "exponential":
            return exponential()
        case "power":
            return node("pow", X, c())
        case "logarithmic":
            return node("log", X)
        case "polynomial":
            return node("mul", X, X)
        case "logistic":
            return node("div", c(), node("add", c(), exponential()))
    raise ValueError(f"unknown family {family!r}")


def family_tree(
    family: str, rng: np.random.Generator, operators: tuple[str, ...], max_size: int
) -> Node:
    """A random tree with one random leaf replaced by the family's core."""
    while True:
        e = random_tree(rng, operators)
        leaves = [i for i, n in enumerate(subtrees(e)) if not n.children]
        e = replace(e, leaves[rng.integers(len(leaves))], core(family, rng))
        if e.size <= max_size:
            return e


def family_operators(family: str) -> tuple[str, ...]:
    """Operators repeated by weight. Foreign ones are rare but never removed."""
    if family not in _SPECIAL:
        raise ValueError(f"unknown family {family!r}")
    likely = _ARITHMETIC | _SPECIAL[family]
    return tuple(op for op in ARITY for _ in range(LIKELY if op in likely else RARE))


def in_family(family: str, e: Node) -> bool:
    """Whether the family's shape appears anywhere. Used to log drift, never to judge."""
    return any(_SHAPES[family](n) for n in subtrees(e))


def _has_x(e: Node) -> bool:
    return any(n.op == "x" for n in subtrees(e))


def _is_exponential(n: Node) -> bool:
    if n.op == "exp":
        return _has_x(n)
    return n.op == "pow" and not _has_x(n.children[0]) and _has_x(n.children[1])


def _is_logistic(n: Node) -> bool:
    if n.op != "div" or n.children[1].op not in ("add", "sub"):
        return False
    return any(_is_exponential(m) for m in subtrees(n.children[1]))


_SHAPES = {
    "exponential": _is_exponential,
    "power": lambda n: n.op == "pow" and _has_x(n.children[0]) and not _has_x(n.children[1]),
    "logarithmic": lambda n: n.op == "log" and _has_x(n),
    "polynomial": lambda n: n.op == "mul" and all(_has_x(c) for c in n.children),
    "logistic": _is_logistic,
}


class FamilyPopulation(Population):
    """Random trees come from one family. Evolution may still leave it."""

    def __init__(self, family: str, *args, **kwargs):
        if family not in FAMILIES:
            raise ValueError(f"unknown family {family!r}")
        super().__init__(*args, **kwargs)
        self.family = family

    def reinject(self, count: int) -> None:
        """Put new family trees in place of weak individuals, even when they score lower."""
        if self._filling():
            return  # every new tree is from the family already
        with self._charged():
            for _ in range(count):
                scored = self._score(self._new_tree())
                if scored is not None and skeleton(scored.expr) not in self._index:
                    self._replace_at(self._tournament(worst=True), scored)

    def _new_candidate(self) -> Node:
        return family_tree(self.family, self._rng, self._operators, self._fit.max_size)
