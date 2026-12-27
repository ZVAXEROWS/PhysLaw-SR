import hashlib

import numpy as np
import pytest

from physlaw.allocator import favor, weights
from physlaw.expr import to_text
from physlaw.families import FAMILIES, family_operators
from physlaw.portfolio import Portfolio, RoundLog
from physlaw.tasks import HARD_LAWS, make_data

DATA = make_data(HARD_LAWS["power_log"], np.random.default_rng(0))


def uniform(fitness):
    return np.full(5, 0.2)


def first(fitness):
    return favor(0, 5, 0.2)


def run(allocate=uniform, budget=10_000, seed=0, **kw):
    p = Portfolio(DATA, budget, seed, allocate, **kw)
    p.run()
    return p


@pytest.mark.parametrize("allocate", [uniform, first])
def test_budget_is_respected(allocate):
    p = run(allocate)
    assert 10_000 - 210 <= p.counter.spent <= 10_000
    assert sum(p.log[-1].spent) == p.counter.spent


def test_arms_start_from_the_same_trees():
    a = Portfolio(DATA, 50_000, 0, uniform)
    b = Portfolio(DATA, 50_000, 0, first)
    for x, y in zip(a.populations, b.populations):
        x.advance(3000)
        y.advance(4000)
        assert len(x.individuals) >= 10
        assert [i.expr for i in x.individuals[:10]] == [i.expr for i in y.individuals[:10]]


def test_favored_family_gets_its_share():
    p = run(first, 50_000)
    assert 0.82 <= p.populations[0].spent / 50_000 <= 0.86


def test_runs_are_repeatable():
    a, b = run(), run()
    assert a.log == b.log and a.history == b.history


@pytest.mark.parametrize("budget", [1, 7, 300])
def test_small_budget_ends_normally(budget):
    p = run(budget=budget)
    assert p.counter.spent <= budget and p.log


def test_log_records_every_round():
    log = run().log
    assert [r.round for r in log] == list(range(1, 11))
    for r in log:
        assert sum(r.weights) == pytest.approx(1)
        assert len(r.fitness) == len(r.spent) == len(FAMILIES)
        assert [type(v) for v in r.in_family] == [bool] * 5


def test_history_only_improves():
    p = run()
    times = [t for t, _ in p.history]
    scores = [i.val_fitness for _, i in p.history]
    assert times == sorted(set(times)) and scores == sorted(set(scores))
    assert p.best == p.history[-1][1]
    assert p.best.val_fitness == max(q.best.val_fitness for q in p.populations if q.best)


def test_allocator_sees_last_rounds_fitness():
    seen = []

    def spy(fitness):
        seen.append(fitness)
        return uniform(fitness)

    log = run(spy).log
    assert seen[0] == [None] * 5
    assert seen[1:] == [r.fitness for r in log[:-1]]


def test_populations_share_the_penalty_schedule():
    p = run()
    assert len({q.progress for q in p.populations}) == 1
    # Nine of ten rounds, plus at most one unfinished candidate per population.
    assert 0.9 <= p.populations[0].progress <= 0.9 + 5 * 210 / 10_000


def test_default_portfolio_is_unchanged(same_rounding):
    p = run()
    text = repr([(t, to_text(i.expr)) for t, i in p.history]) + repr(p.log)
    assert hashlib.sha256(text.encode()).hexdigest()[:16] == "aec8e275d1512d2c"


def test_own_operators_reach_each_population():
    p = Portfolio(DATA, 1000, 0, uniform, own_operators=True)
    for q in p.populations:
        assert q._operators == family_operators(q.family)


def test_own_operator_arms_start_from_the_same_trees():
    a = Portfolio(DATA, 50_000, 0, uniform, own_operators=True)
    b = Portfolio(DATA, 50_000, 0, first, own_operators=True)
    for x, y in zip(a.populations, b.populations):
        x.advance(3000)
        y.advance(4000)
        assert len(x.individuals) >= 10
        assert [i.expr for i in x.individuals[:10]] == [i.expr for i in y.individuals[:10]]


def advised(fitness, advice):
    return weights(np.zeros(5), 0.2, 1.0, 2.0, advice)


def test_own_operator_portfolio_without_advice_is_unchanged(same_rounding):
    p = run(own_operators=True)
    text = repr([(t, to_text(i.expr)) for t, i in p.history]) + repr(p.log)
    assert hashlib.sha256(text.encode()).hexdigest()[:16] == "8cfb33768f1fe26f"
    assert type(p.log[0]) is RoundLog


def test_advice_is_asked_for_twice_and_kept_in_between():
    answers = [np.array([1.0, 0, 0, 0, 0]), np.array([0, 0, 0, 0, 1.0])]
    seen = []

    def advise(evidence):
        seen.append(evidence)
        return answers[len(seen) - 1]

    log = run(advised, advise=advise).log
    assert len(seen) == 2
    assert [r.advice for r in log] == [[0] * 5] + [[1, 0, 0, 0, 0]] * 3 + [[0, 0, 0, 0, 1]] * 6
    assert [r.evidence for r in log] == [None, seen[0], None, None, seen[1]] + [None] * 5
    assert log[0].weights == pytest.approx([0.2] * 5)
    assert log[1].weights[0] == max(log[1].weights) > 0.2 and log[9].weights[4] > 0.2


def test_asking_for_advice_costs_no_budget_and_no_randomness():
    plain = run(own_operators=True)
    asked = run(
        lambda fitness, advice: uniform(fitness), own_operators=True, advise=lambda e: np.zeros(5)
    )
    assert asked.history == plain.history and asked.counter.spent == plain.counter.spent
