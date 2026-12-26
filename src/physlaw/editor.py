"""Structural editor: small changes from a fixed list, to the best formula of each hypothesis.

Whoever chooses, code checks and applies the edit, and fitness judges the result. No edit and no
chain of edits can add as many nodes as the smallest law has, so no law can be written this way.
"""

import json
from collections.abc import Callable
from dataclasses import asdict, dataclass

import numpy as np

from physlaw.advice import Evidence
from physlaw.expr import ARITY, Node, X, const, node, skeleton
from physlaw.families import FAMILIES
from physlaw.fitness import FitnessConfig
from physlaw.llm import FIELDS, Advisor, by_family, evidence_values
from physlaw.local import LocalConfig
from physlaw.population import MAX_INSERTED, replace, subtrees

KINDS = ("replace", "wrap", "delete", "insert")
MAX_SIZE = FitnessConfig().max_size
_C = const(1.0)  # fitted before the formula is judged

_WRAPS: dict[str, Callable[[Node], Node]] = {
    "exp(N)": lambda n: node("exp", n),
    "log(N)": lambda n: node("log", n),
    "N + C": lambda n: node("add", n, _C),
    "N * C": lambda n: node("mul", n, _C),
    "N ** C": lambda n: node("pow", n, _C),
    "C / N": lambda n: node("div", _C, n),
    "N + x": lambda n: node("add", n, X),
    "N * x": lambda n: node("mul", n, X),
    "N / x": lambda n: node("div", n, X),
}
_PARTS = {
    "x * x": node("mul", X, X),
    "C * x": node("mul", _C, X),
    "x ** C": node("pow", X, _C),
    "log(x)": node("log", X),
    "exp(x)": node("exp", X),
}
_INSERTS: dict[str, Callable[[Node], Node]] = {
    f"N {sign} {text}": lambda n, op=op, part=part: node(op, n, part)
    for sign, op in (("+", "add"), ("*", "mul"))
    for text, part in _PARTS.items()
}
_CHOICES_OF = {
    "replace": tuple(ARITY), "wrap": tuple(_WRAPS), "delete": ("",), "insert": tuple(_INSERTS),
}
CHOICES = tuple(c for kind in KINDS for c in _CHOICES_OF[kind])


class BadEdit(ValueError):
    """The edit is not on the list, or does not fit the formula."""


@dataclass(frozen=True)
class Edit:
    kind: str
    node: int  # position in the formula, as `subtrees` counts
    choice: str = ""


@dataclass(frozen=True)
class EditRequest:
    """What an editor may see. Lists follow the order of FAMILIES. Holds no fitness."""

    evidence: Evidence
    formulas: tuple[Node | None, ...]  # None: no valid formula yet
    rooms: tuple[int, ...]  # nodes that edits may still add


Editor = Callable[[EditRequest], list[Edit | None]]


def apply(e: Node, edit: Edit) -> tuple[Node, int]:
    """The edited formula and the number of nodes that the edit added."""
    if edit.choice not in _CHOICES_OF.get(edit.kind, ()):
        raise BadEdit(f"{edit.kind} {edit.choice!r} is not on the list")
    if not 0 <= edit.node < e.size:
        raise BadEdit(f"there is no node {edit.node}")
    target = list(subtrees(e))[edit.node]
    if edit.kind == "replace":
        if not target.children or target.op == edit.choice \
                or ARITY[edit.choice] != len(target.children):
            raise BadEdit(f"{edit.choice} cannot replace {target.op}")
        return replace(e, edit.node, node(edit.choice, *target.children)), 1
    if edit.kind == "delete":
        return _without(e, edit.node), 0
    new = (_WRAPS | _INSERTS)[edit.choice](target)
    return replace(e, edit.node, new), new.size - target.size


def _without(e: Node, index: int) -> Node:
    at = 0
    for parent in subtrees(e):
        if len(parent.children) == 2:
            left, right = parent.children
            if index == at + 1:
                return replace(e, at, right)
            if index == at + 1 + left.size:
                return replace(e, at, left)
        at += 1
    raise BadEdit("only an input of an operator with two inputs can be deleted")


def menu(e: Node, room: int) -> list[Edit]:
    """Every edit that fits this formula, adds at most `room` nodes and keeps it small enough."""
    found = []
    for kind in KINDS:
        for i in range(e.size):
            for choice in _CHOICES_OF[kind]:
                edit = Edit(kind, i, choice)
                try:
                    new, added = apply(e, edit)
                except BadEdit:
                    continue
                if added <= room and new.size <= MAX_SIZE:
                    found.append(edit)
    return found


def random_editor(rng: np.random.Generator) -> Editor:
    """The control: first a random kind of edit, then a random one of that kind."""

    def choose(e: Node | None, room: int) -> Edit | None:
        options = menu(e, room) if e else []
        kinds = [k for k in KINDS if any(o.kind == k for o in options)]
        if not kinds:
            return None
        kind = kinds[rng.integers(len(kinds))]
        same = [o for o in options if o.kind == kind]
        return same[rng.integers(len(same))]

    return lambda request: [choose(e, room) for e, room in zip(request.formulas, request.rooms)]


SYSTEM = """\
You help a symbolic regression search. Five searches look for a formula
y = f(x), each built around one hypothesis: exponential, power, logarithmic,
polynomial, logistic. The true formula may combine a hypothesis with simple
terms such as a line or a square.

For each hypothesis you get its best formula so far, with every constant shown
as C, and the shape of what that formula fails to explain. Residuals are
divided by their own spread, so their size says nothing about how good a
formula is. Structure in them means something is still missing.

For each hypothesis, choose one small edit that could explain the remaining
structure, or none. Constants are fitted again after the edit, and the search
keeps the result only if it is better."""

RULES = f"""\
Each formula has numbered nodes, and N is the node with the number you give.
may_add is the most nodes an edit may add to that formula.

kind      what it does                                     choice
replace   changes the operator of N, same number of        {", ".join(ARITY)}
          inputs, adds 1
wrap      puts N into a small expression, adds 1 or 2      {", ".join(_WRAPS)}
delete    removes N, the other input of its operator       empty text
          takes its place, adds 0
insert    adds or multiplies a small term, adds 3 or 4     {", ".join(_INSERTS)}
none      no edit                                          empty text
"""

FORMAT = """\
Answer with one JSON object and nothing else. It has exactly these five keys:
exponential, power, logarithmic, polynomial, logistic. Each value is an object
with "reason" (one short sentence), "kind", "node" (a number) and "choice"."""

_EDIT = {
    "type": "object",
    "properties": {
        "reason": {"type": "string"},
        "kind": {"type": "string", "enum": [*KINDS, "none"]},
        "node": {"type": "integer"},
        "choice": {"type": "string", "enum": list(CHOICES)},
    },
    "required": ["reason", "kind", "node", "choice"],
    "additionalProperties": False,
}
SCHEMA = {
    "type": "object",
    "properties": {family: _EDIT for family in FAMILIES},
    "required": list(FAMILIES),
    "additionalProperties": False,
}


def edit_question(r: EditRequest) -> str:
    formulas = {
        family: None if e is None else {
            "formula": skeleton(e),
            "nodes": [f"{i}: {skeleton(n)}" for i, n in enumerate(subtrees(e))],
            "may_add": room,
        }
        for family, e, room in zip(FAMILIES, r.formulas, r.rooms)
    }
    values = evidence_values(r.evidence) | {"formulas": formulas}
    return f"{RULES}\n{FIELDS}{json.dumps(values, allow_nan=False)}"


@dataclass(frozen=True)
class EditConfig(LocalConfig):
    def prompt(self, e: EditRequest) -> tuple[str, str, str, dict]:
        return SYSTEM, f"{edit_question(e)}\n\n{FORMAT}", "edits", SCHEMA


class EditAdvisor(Advisor):
    """Callable as Portfolio's `edit`. The record holds the edits in the field `advice`."""

    def _check(self, answer: object) -> tuple[str | None, list | None]:
        opinions = by_family(answer)
        if opinions is None:
            return "wrong families", None
        edits = []
        for o in opinions:
            kind, number, choice = (o.get(name) for name in ("kind", "node", "choice"))
            if kind not in (*KINDS, "none") or type(number) is not int or choice not in CHOICES:
                return "not an edit from the list", None
            if kind == "none":
                edits.append(None)
            else:
                edits.append(asdict(Edit(kind, number, "" if kind == "delete" else choice)))
        return None, edits

    def _result(self, edits: list | None) -> list[Edit | None]:
        return [Edit(**e) if e else None for e in edits or [None] * len(FAMILIES)]
