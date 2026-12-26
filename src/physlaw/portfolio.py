"""Runs one population per hypothesis on a shared budget, in rounds."""

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from physlaw.advice import Evidence, gather
from physlaw.allocator import split
from physlaw.editor import Edit, Editor, EditRequest, apply, menu
from physlaw.expr import ARITY, skeleton
from physlaw.families import FAMILIES, FamilyPopulation, family_operators, in_family
from physlaw.fitness import BudgetExhausted, Counter
from physlaw.population import MAX_INSERTED, Individual, SearchConfig
from physlaw.tasks import Data

# Best validation fitness per family in (None: no valid formula yet), weights out.
# With an advisor, the current advice is passed as a second argument.
Allocate = Callable[..., np.ndarray]
Advise = Callable[[Evidence], np.ndarray]


@dataclass(frozen=True)
class RoundLog:
    """State at the end of a round. Lists follow the order of FAMILIES."""

    round: int
    weights: list[float]
    fitness: list[float | None]
    spent: list[int]
    in_family: list[bool]  # whether each best formula still shows its family's shape


@dataclass(frozen=True)
class AdvisedRound(RoundLog):
    advice: list[float]
    evidence: Evidence | None  # what the advisor saw; None when it was not asked


@dataclass(frozen=True)
class EditLog:
    round: int
    family: str
    formula: str | None  # before the edit, without its constants
    kind: str | None
    node: int | None
    choice: str | None
    added: int
    outcome: str  # entered, too weak, not valid, invalid (edit refused), none, no budget
    evaluations: int


class Portfolio:
    def __init__(
        self,
        data: Data,
        budget: int,
        seed: int,
        allocate: Allocate,
        rounds: int = 10,
        population_size: int = 100,
        reinject: int = 3,
        own_operators: bool = False,
        advise: Advise | None = None,
        advise_at: tuple[int, ...] = (2, 5),
        edit: Editor | None = None,
        edit_at: tuple[int, ...] = (3, 6),
    ):
        self.counter = Counter(budget)
        self.best: Individual | None = None
        self.history: list[tuple[int, Individual]] = []
        self.log: list[RoundLog] = []
        self.populations = [
            FamilyPopulation(
                family,
                data,
                self.counter,
                np.random.default_rng([seed, 1, i]),
                operators=family_operators(family) if own_operators else tuple(ARITY),
                search=SearchConfig(population_size=population_size),
            )
            for i, family in enumerate(FAMILIES)
        ]
        self._allocate = allocate
        self._grants = split(budget, np.full(rounds, 1 / rounds))
        self._reinject = reinject
        self._train = data.train
        self._advise = advise
        self._advise_at = advise_at
        self._advice = np.zeros(len(FAMILIES))
        self._edit = edit
        self._edit_at = edit_at
        self._planned: dict[int, tuple[Individual | None, Edit | None]] = {}
        self.edits: list[EditLog] = []

    def run(self) -> None:
        for number, grant in enumerate(self._grants, start=1):
            evidence = None
            if self._advise is None:
                w = self._allocate(self._fitness())
            else:
                if number in self._advise_at:
                    evidence = gather(self._train, self.populations)
                    self._advice = np.asarray(self._advise(evidence), dtype=float)
                w = self._allocate(self._fitness(), self._advice)
            if self._edit is not None and number in self._edit_at:
                self._plan_edits()
            try:
                self._round(number, split(grant, w))
            except BudgetExhausted:
                pass  # earlier overspending has used up the end of the budget
            for i in sorted(self._planned):
                self._log_edit(number, i, "no budget")
            self._record(number, w, evidence)

    def _round(self, number: int, shares: list[int]) -> None:
        progress = self.counter.fraction
        for p in self.populations:
            p.progress = progress
        k = len(self.populations)
        for step in range(k):
            i = (number + step) % k
            p = self.populations[i]
            seen = len(p.history)
            try:
                if number > 1:
                    p.reinject(self._reinject)
                if i in self._planned:
                    self._apply_edit(number, i)
                p.advance(shares[i])
            finally:
                self._update_best(p.history[seen:])

    def _plan_edits(self) -> None:
        origins = [p.best for p in self.populations]
        request = EditRequest(
            gather(self._train, self.populations),
            tuple(o.expr if o else None for o in origins),
            tuple(MAX_INSERTED - o.edited if o else 0 for o in origins),
        )
        self._planned = dict(enumerate(zip(origins, self._edit(request), strict=True)))

    def _apply_edit(self, number: int, i: int) -> None:
        """Fitness decides whether the edited formula enters. The population pays for it."""
        origin, edit = self._planned[i]
        if edit is None:
            return self._log_edit(number, i, "none")
        if origin is None or edit not in menu(origin.expr, MAX_INSERTED - origin.edited):
            return self._log_edit(number, i, "invalid")
        new, added = apply(origin.expr, edit)
        p = self.populations[i]
        before, outcome = p.spent, "no budget"
        try:
            entered = p.challenge_edited(new, origin, added)
            outcome = {None: "not valid", True: "entered", False: "too weak"}[entered]
        finally:
            self._log_edit(number, i, outcome, added, p.spent - before)

    def _log_edit(
        self, number: int, i: int, outcome: str, added: int = 0, evaluations: int = 0
    ) -> None:
        origin, edit = self._planned.pop(i)
        self.edits.append(EditLog(
            number, FAMILIES[i], skeleton(origin.expr) if origin else None,
            *((edit.kind, edit.node, edit.choice) if edit else (None, None, None)),
            added, outcome, evaluations,
        ))

    def _update_best(self, found: list[tuple[int, Individual]]) -> None:
        for spent, i in found:
            if self.best is None or i.val_fitness > self.best.val_fitness:
                self.best = i
                self.history.append((spent, i))

    def _fitness(self) -> list[float | None]:
        return [p.best.val_fitness if p.best else None for p in self.populations]

    def _record(self, number: int, w: np.ndarray, evidence: Evidence | None) -> None:
        state = dict(
            round=number,
            weights=w.tolist(),
            fitness=self._fitness(),
            spent=[p.spent for p in self.populations],
            in_family=[
                p.best is None or in_family(p.family, p.best.expr) for p in self.populations
            ],
        )
        if self._advise is None:
            self.log.append(RoundLog(**state))
        else:
            advice = self._advice.tolist()
            self.log.append(AdvisedRound(**state, advice=advice, evidence=evidence))
