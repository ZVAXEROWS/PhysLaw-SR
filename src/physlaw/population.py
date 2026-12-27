"""One steady-state genetic programming population."""

from __future__ import annotations

import math
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass

import numpy as np

from physlaw.constraints import Constraints
from physlaw.expr import ARITY, Node, X, const, skeleton
from physlaw.fitness import (
    BudgetExhausted,
    Counter,
    FitnessConfig,
    accuracy,
    base_score,
    lambda_at,
    nmse,
    penalized,
    target_values,
    y_scale,
)
from physlaw.fitting import fit_constants
from physlaw.tasks import Data, Split

P_EARLY_LEAF = 0.3
CONSTANT_RANGE = 3.0
MUTATION_DEPTH = 2
# Nodes that structural edits may add to one line of descent. The smallest law has 5.
MAX_INSERTED = 4


@dataclass(frozen=True)
class SearchConfig:
    population_size: int = 600
    tournament: int = 5
    p_crossover: float = 0.5
    duplicate_tries: int = 50


@dataclass(frozen=True)
class Individual:
    expr: Node
    base: float
    val_fitness: float
    edits: frozenset[tuple[int, int]] = frozenset()  # (number, nodes added) of each ancestor edit

    @property
    def edited(self) -> int:
        return _added(self.edits)


def _added(edits: frozenset[tuple[int, int]]) -> int:
    return sum(nodes for _, nodes in edits)


def random_tree(rng: np.random.Generator, operators: tuple[str, ...], max_depth: int = 4) -> Node:
    """A root operator when there is one, then leaves at random or at max_depth."""

    def grow(depth: int) -> Node:
        leaf = depth == max_depth or (depth > 0 and rng.random() < P_EARLY_LEAF)
        if leaf or not operators:
            if rng.random() < 0.5:
                return X
            return const(rng.uniform(-CONSTANT_RANGE, CONSTANT_RANGE))
        op = operators[rng.integers(len(operators))]
        return Node(op, tuple(grow(depth + 1) for _ in range(ARITY[op])))

    return grow(0)


def subtrees(e: Node) -> Iterator[Node]:
    yield e
    for c in e.children:
        yield from subtrees(c)


def replace(e: Node, index: int, new: Node) -> Node:
    """Replace the subtree at a pre-order index."""
    if index == 0:
        return new
    index -= 1
    children = list(e.children)
    for i, c in enumerate(children):
        if index < c.size:
            children[i] = replace(c, index, new)
            break
        index -= c.size
    return Node(e.op, tuple(children), e.value)


def crossover(a: Node, b: Node, rng: np.random.Generator) -> Node:
    donor = list(subtrees(b))[rng.integers(b.size)]
    return replace(a, int(rng.integers(a.size)), donor)


def mutate(e: Node, rng: np.random.Generator, operators: tuple[str, ...]) -> Node:
    nodes = list(subtrees(e))

    def pick(indices: list[int]) -> int:
        return indices[rng.integers(len(indices))]

    kind = rng.integers(4)
    if kind == 1:
        swaps = {
            i: [o for o in operators if o != n.op and ARITY[o] == len(n.children)]
            for i, n in enumerate(nodes)
            if n.children
        }
        usable = [i for i, options in swaps.items() if options]
        if usable:
            i = pick(usable)
            op = swaps[i][rng.integers(len(swaps[i]))]
            return replace(e, i, Node(op, nodes[i].children))
    elif kind == 2:
        constants = [i for i, n in enumerate(nodes) if n.op == "const"]
        if constants:
            i = pick(constants)
            return replace(e, i, const(nodes[i].value * rng.lognormal()))
    elif kind == 3:
        inner = [i for i, n in enumerate(nodes) if n.children]
        if inner:
            i = pick(inner)
            return replace(e, i, nodes[i].children[rng.integers(len(nodes[i].children))])
    new = random_tree(rng, operators, MUTATION_DEPTH)
    return replace(e, int(rng.integers(e.size)), new)


class Population:
    """Evolves until the counter runs out. Skeletons are unique within the population.

    `run` uses the whole counter. `advance` works in grants, for populations sharing one.
    """

    def __init__(
        self,
        data: Data,
        counter: Counter,
        rng: np.random.Generator,
        operators: tuple[str, ...] = tuple(ARITY),
        search: SearchConfig = SearchConfig(),
        fit: FitnessConfig = FitnessConfig(),
        seeds: tuple[Node, ...] = (),
        constraints: Constraints | None = None,
    ):
        if any(s.size > fit.max_size for s in seeds):
            raise ValueError("a seed expression is larger than max_size")
        self.counter = counter
        self.best: Individual | None = None
        self.history: list[tuple[int, Individual]] = []
        self.individuals: list[Individual] = []
        self.progress: float | None = None  # replaces counter.fraction when set
        self.spent = 0
        self._granted = 0
        self._filled = False
        self._failures = 0
        self._index: dict[str, int] = {}
        self._child_edits: frozenset[tuple[int, int]] = frozenset()  # set by _breed
        self._edit_number = 0
        self._data = data
        self._scale = y_scale(data.train)
        self._rng = rng
        self._operators = operators
        self._search = search
        self._fit = fit
        self._seeds = list(seeds)
        has_rules = constraints is not None and (constraints.hard or constraints.soft)
        self._constraints = constraints if has_rules else None

    def run(self) -> None:
        try:
            while True:
                self._next()
        except BudgetExhausted:
            pass

    def advance(self, grant: int) -> None:
        """Spend a grant in whole candidates. Overspending is paid back from the next one."""
        self._granted += grant
        while self.spent < self._granted:
            self._next()

    def _next(self) -> None:
        """Handle one candidate: a seed, then a random tree while filling, then a child."""
        with self._charged():
            if self._seeds:
                self._add(self._seeds.pop(0))
            elif self._filling():
                self._failures = 0 if self._add(self._new_tree()) else self._failures + 1
            else:
                self._step()

    @contextmanager
    def _charged(self) -> Iterator[None]:
        before = self.counter.spent
        try:
            yield
        finally:
            self.spent += self.counter.spent - before

    def _filling(self) -> bool:
        """Stop short when new trees stop helping, so a small operator set still evolves."""
        stuck = self.individuals and self._failures >= self._search.duplicate_tries
        if stuck or len(self.individuals) >= self._search.population_size:
            self._filled = True
        return not self._filled

    def _step(self) -> None:
        child = self._breed()
        scored = self._score(child, self._child_edits)
        if scored is not None:
            self._challenge(scored)

    def _challenge(self, scored: Individual) -> bool:
        """It replaces its twin, or else a weak individual, if it is fitter."""
        twin = self._index.get(skeleton(scored.expr))
        slot = self._tournament(worst=True) if twin is None else twin
        if self._fitness(scored) <= self._fitness(self.individuals[slot]):
            return False
        self._replace_at(slot, scored)
        return True

    def challenge_edited(self, e: Node, origin: Individual, added: int) -> bool | None:
        """Judge an edit of `origin` like any child. None when the result is not valid."""
        edits = origin.edits
        if added:
            self._edit_number += 1
            edits |= {(self._edit_number, added)}
        if _added(edits) > MAX_INSERTED:
            raise ValueError("this lineage has no room for the edit")
        with self._charged():
            scored = self._score(e, edits)
        return None if scored is None else self._challenge(scored)

    def _replace_at(self, slot: int, scored: Individual) -> None:
        del self._index[skeleton(self.individuals[slot].expr)]
        self.individuals[slot] = scored
        self._index[skeleton(scored.expr)] = slot

    def _add(self, e: Node) -> bool:
        scored = self._score(e)
        if scored is None or skeleton(e) in self._index:
            return False
        self._index[skeleton(e)] = len(self.individuals)
        self.individuals.append(scored)
        return True

    def _breed(self) -> Node:
        """A child worth scoring: small enough, and new unless only its constants moved."""
        for _ in range(self._search.duplicate_tries):
            chosen = self.individuals[self._tournament()]
            parent, edits = chosen.expr, chosen.edits
            if self._rng.random() < self._search.p_crossover:
                other = self.individuals[self._tournament()]
                child = crossover(parent, other.expr, self._rng)
                edits |= other.edits
            else:
                child = mutate(parent, self._rng, self._operators)
            if child.size > self._fit.max_size or child == parent or _added(edits) > MAX_INSERTED:
                continue
            key = skeleton(child)
            if key not in self._index or key == skeleton(parent):
                self._child_edits = edits
                return child
        self._child_edits = frozenset()
        return self._sized_tree()

    def _new_tree(self) -> Node:
        for _ in range(self._search.duplicate_tries):
            e = self._sized_tree()
            if skeleton(e) not in self._index:
                return e
        return self._sized_tree()

    def _sized_tree(self) -> Node:
        while True:
            e = self._new_candidate()
            if e.size <= self._fit.max_size:
                return e

    def _new_candidate(self) -> Node:
        return random_tree(self._rng, self._operators)

    def _tournament(self, worst: bool = False) -> int:
        entrants = self._rng.integers(len(self.individuals), size=self._search.tournament)
        choose = min if worst else max
        return int(choose(entrants, key=lambda i: self._fitness(self.individuals[i])))

    def _fitness(self, i: Individual) -> float:
        t = self.counter.fraction if self.progress is None else self.progress
        lam = lambda_at(t, self._fit)
        return penalized(i.base, i.expr.size, lam, self._fit)

    def _score(
        self, e: Node, edits: frozenset[tuple[int, int]] = frozenset()
    ) -> Individual | None:
        """None when the expression is invalid on a split or breaks a hard constraint."""
        fitted, train_err = fit_constants(e, self._data.train, self.counter)
        if not math.isfinite(train_err):
            return None
        physics = None
        if self._constraints is not None:
            values = self.counter.predict(fitted, self._constraints.grid)
            if not self._constraints.allows(values):
                return None
            physics = self._constraints.physics_score(values)
        holdout_err = self._error(fitted, self._data.holdout)
        if not math.isfinite(holdout_err):
            return None
        val_err = self._error(fitted, self._data.validation)
        if not math.isfinite(val_err):
            return None
        scored = Individual(
            expr=fitted,
            base=base_score(accuracy(train_err), accuracy(holdout_err), self._fit, physics),
            val_fitness=penalized(
                accuracy(val_err), e.size, self._fit.lambda_fixed, self._fit
            ),
            edits=edits,
        )
        if self.best is None or scored.val_fitness > self.best.val_fitness:
            self.best = scored
            self.history.append((self.counter.spent, scored))
        return scored

    def _error(self, e: Node, split: Split) -> float:
        return nmse(target_values(e, split, self.counter), split.y, self._scale)
