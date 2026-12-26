"""Other methods on the same data: PySR, and a small version of LLM-SR.

They search on the train and holdout splits together. PhysLaw-SR also uses both, so no method
sees less. The validation split only chooses the final formula, by the same rule for all.
"""

import ast
import math
import time
from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np

from physlaw.expr import Node, X, const, get_constants, node, set_constants, skeleton
from physlaw.fitness import (
    BudgetExhausted,
    Counter,
    FitnessConfig,
    accuracy,
    nmse,
    penalized,
    y_scale,
)
from physlaw.fitting import fit_constants
from physlaw.llm import Advisor
from physlaw.local import LocalConfig
from physlaw.population import Individual
from physlaw.tasks import Data, Split

FIT = FitnessConfig()
MAX_TEXT = 400  # characters in an answer of the model
MAX_PYSR_TEXT = 5_000  # PySR writes every constant with all its digits
_BINARY = {ast.Add: "add", ast.Sub: "sub", ast.Mult: "mul", ast.Div: "div", ast.Pow: "pow"}


@dataclass(frozen=True)
class Found:
    best: Individual | None
    evaluations: int | None  # None: the method does not report them
    seconds: float
    refused: int = 0  # formulas that `parse` did not accept


def parse(text: str, longest: int = MAX_TEXT) -> Node:
    """A formula in x and C, as a tree. ValueError for anything else. Nothing is executed."""
    if not isinstance(text, str) or not 0 < len(text) <= longest:
        raise ValueError("not a short text")
    try:
        e = _node(ast.parse(text.strip().replace("^", "**"), mode="eval").body)
    except (SyntaxError, RecursionError, MemoryError) as err:
        raise ValueError("not a formula") from err
    if e.size > FIT.max_size:
        raise ValueError("too large")
    return e


def _node(a: ast.AST) -> Node:
    match a:
        case ast.Name(id="x"):
            return X
        case ast.Name(id="C"):
            return const(1.0)
        case ast.Constant(value=v) if type(v) in (int, float) and abs(v) < 1e300:
            return const(v)
        case ast.UnaryOp(op=ast.UAdd(), operand=inner):
            return _node(inner)
        case ast.UnaryOp(op=ast.USub(), operand=inner):
            e = _node(inner)
            return const(-e.value) if e.op == "const" else node("mul", const(-1.0), e)
        case ast.BinOp(left=left, op=op, right=right) if type(op) in _BINARY:
            return node(_BINARY[type(op)], _node(left), _node(right))
        case ast.Call(func=ast.Name(id="exp" | "log" as name), args=[inner], keywords=[]):
            return node(name, _node(inner))
    raise ValueError("not a formula in x")


def search_split(data: Data) -> Split:
    x = np.concatenate([data.train.x, data.holdout.x])
    y = np.concatenate([data.train.y, data.holdout.y])
    order = np.argsort(x, kind="stable")
    return Split(x[order], y[order])


def _judged(
    e: Node, data: Data, counter: Counter, starts: tuple[np.ndarray, ...] = ()
) -> tuple[Individual, float] | None:
    """The formula with its constants fitted, and its error on the search data."""
    split = search_split(data)
    tries = [e, *(set_constants(e, s) for s in starts)]
    fitted, err = min((fit_constants(t, split, counter) for t in tries), key=lambda f: f[1])
    if not math.isfinite(err):
        return None
    values = counter.predict(fitted, data.validation.x)
    val_err = nmse(values, data.validation.y, y_scale(data.train))
    if not math.isfinite(val_err):
        return None
    fitness = penalized(accuracy(val_err), fitted.size, FIT.lambda_fixed, FIT)
    return Individual(fitted, accuracy(err), fitness), err


# --- PySR ---


def _regressor():
    from pysr import PySRRegressor  # optional: uv sync --group baselines

    return PySRRegressor


_warm = False


def pysr(
    data: Data, seed: int, evaluations: int | None = None, seconds: float | None = None
) -> Found:
    """One search with exactly one limit. Its evaluations are counted by PySR itself."""
    if (evaluations is None) == (seconds is None):
        raise ValueError("give either evaluations or seconds")
    global _warm
    s = search_split(data)
    x = s.x.reshape(-1, 1)
    if not _warm:  # compiling is not search time
        _build(0, {"max_evals": 1000}).fit(x, s.y, variable_names=["x"])
        _warm = True
    limit = {"max_evals": evaluations} if seconds is None else {"timeout_in_seconds": seconds}
    model = _build(seed, limit)
    began = time.perf_counter()
    model.fit(x, s.y, variable_names=["x"])
    took = time.perf_counter() - began
    found, refused = [], 0
    for text in model.equations_["equation"]:
        try:
            found.append(_judged(parse(text, MAX_PYSR_TEXT), data, Counter(10**9)))
        except ValueError:
            refused += 1  # such as nan
    best = max((i for i, _ in filter(None, found)), key=lambda i: i.val_fitness, default=None)
    return Found(best, None, took, refused)


def _build(seed: int, limit: dict):
    return _regressor()(
        niterations=10**7,  # so that the limit ends the search
        binary_operators=["+", "-", "*", "/", "^"],
        unary_operators=["exp", "log"],
        constraints={"^": (-1, 1)},  # as its documentation advises
        maxsize=FIT.max_size,
        precision=64,
        parallelism="serial",
        deterministic=True,
        random_state=seed,
        progress=False,
        verbosity=0,
        temp_equation_file=True,
        delete_tempfiles=True,
        **limit,
    )


# --- LLM-SR, after github.com/deep-symbolic-mathematics/LLM-SR ---

ISLANDS = 10
SHOWN = 2  # earlier formulas per question
SAMPLES = 4  # answers per question
TEMPERATURE = 0.1
PERIOD = 30_000
STARTS = 5  # a fit from C = 1 alone often fails, even for the right formula


@dataclass(frozen=True)
class FormulaRequest:
    formulas: tuple[str, ...]  # from worse to better, with constants shown as C


Ask = Callable[[FormulaRequest, int], str | None]


@dataclass
class _Island:
    clusters: dict[float, list[str]] = field(default_factory=dict)  # by score
    count: int = 0

    def add(self, score: float, text: str) -> None:
        self.clusters.setdefault(score, []).append(text)
        self.count += 1

    def sample(self, rng: np.random.Generator) -> tuple[str, ...]:
        scores = np.array(list(self.clusters))
        temperature = TEMPERATURE * (1 - (self.count % PERIOD) / PERIOD)
        size = min(len(scores), SHOWN)
        chosen = sorted(rng.choice(scores, size=size, p=_softmax(scores / temperature)))
        return tuple(self._short(self.clusters[s], rng) for s in chosen)

    @staticmethod
    def _short(texts: list[str], rng: np.random.Generator) -> str:
        lengths = np.array([len(t) for t in texts])
        p = _softmax(-(lengths - lengths.min()) / (lengths.max() + 1e-6))
        return texts[rng.choice(len(texts), p=p)]


def _softmax(v: np.ndarray) -> np.ndarray:
    p = np.exp(v - v.max())
    return p / p.sum()


def llmsr(data: Data, budget: int, answers: int, seed: int | tuple[int, ...], ask: Ask) -> Found:
    """The model writes formulas from the best earlier ones. Stops at either limit."""
    began = time.perf_counter()
    counter, rng = Counter(budget), np.random.default_rng([*np.atleast_1d(seed), 4])
    islands = [_Island() for _ in range(ISLANDS)]
    best: Individual | None = None
    refused = 0

    def judge(e: Node, targets: list[_Island]) -> None:
        nonlocal best
        k = len(get_constants(e))
        starts = tuple(rng.normal(0, 2, (STARTS - 1, k))) if k else ()
        judged = _judged(e, data, counter, starts)
        if judged is None:
            return
        individual, err = judged
        for island in targets:
            island.add(-err, skeleton(e))
        if best is None or individual.val_fitness > best.val_fitness:
            best = individual

    try:
        judge(parse("C * x + C"), islands)
        for number in range(answers):
            if number % SAMPLES == 0:
                island = islands[rng.integers(ISLANDS)]
                request = FormulaRequest(island.sample(rng))
            text = ask(request, int(rng.integers(4_000_000)))  # another draw for every answer
            try:
                e = parse(text)
            except ValueError:
                refused += 1
                continue
            judge(e, [island])
    except BudgetExhausted:
        pass
    return Found(best, counter.spent, time.perf_counter() - began, refused)


SYSTEM = """\
You discover the structure of scientific formulas y = f(x). You get earlier
versions of a formula, from worse to better. Write the next version, with a
better structure."""

RULES = f"""\
Allowed: x, C, numbers, + - * / **, exp() and log(). C is a constant that is
fitted to the data for you, and every C may get another value. At most
{FIT.max_size} symbols and operators in total."""


@dataclass(frozen=True)
class FormulaConfig(LocalConfig):
    def prompt(self, e: FormulaRequest) -> tuple[str, str, str, dict]:
        n = len(e.formulas)
        lines = [f"f_v{i}(x) = {f}" for i, f in enumerate(e.formulas)]
        asked = "\n".join([
            RULES, "", *lines, "",
            f"Write f_v{n}(x), an improved version of f_v{n - 1}. Answer with one JSON "
            'object and nothing else: {"formula": "..."}, with only the right side.',
        ])
        schema = {
            "type": "object",
            "properties": {"formula": {"type": "string"}},
            "required": ["formula"],
            "additionalProperties": False,
        }
        return SYSTEM, asked, "formula", schema


class FormulaAdvisor(Advisor):
    """The record holds the formula in the field `advice`. An unusable formula is an answer too."""

    def _check(self, answer: object) -> tuple[str | None, str | None]:
        text = answer.get("formula") if isinstance(answer, dict) else None
        return (None, text) if isinstance(text, str) else ("no formula", None)

    def _result(self, text: str | None) -> str | None:
        return text
