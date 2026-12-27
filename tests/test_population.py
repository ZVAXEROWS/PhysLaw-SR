import dataclasses
import hashlib

import numpy as np
import pytest

from physlaw.constraints import Constraints
from physlaw.expr import evaluate, to_text
from physlaw.fitness import Counter, FitnessConfig, lambda_at, penalized
from physlaw.population import Population, SearchConfig
from physlaw.tasks import DEV_LAWS, LAWS, Data, Split, make_data

SMALL = SearchConfig(population_size=30)


def run(law="exponential", budget=5000, seed=0, data=None, **kw):
    data = data or make_data(DEV_LAWS[law], np.random.default_rng(seed))
    p = Population(data, Counter(budget), np.random.default_rng(seed), search=SMALL, **kw)
    p.run()
    return p


def test_spends_budget_exactly():
    assert run().counter.spent == 5000


def test_deterministic():
    assert run().best == run().best


def test_history_improves_and_ends_at_best():
    h = run().history
    scores = [i.val_fitness for _, i in h]
    assert scores == sorted(scores) and h[-1][1] == run().best


def test_max_size_respected():
    assert all(i.expr.size <= 30 for i in run().individuals)


def test_seed_expression_is_used():
    assert run(seeds=(DEV_LAWS["exponential"].expr,)).best.val_fitness > 0.95


def test_tiny_budget_returns_none():
    assert run(budget=1).best is None


def test_non_positive_x():
    x = np.linspace(-2, 2, 40)
    s = Split(x, x**2)
    assert run(data=Data(s, s, s, s)).best is not None


def test_tiny_search_space_ends():
    p = run(operators=("add",), budget=2000)
    assert p.counter.spent == 2000


def test_test_split_is_never_used():
    d = make_data(DEV_LAWS["power"], np.random.default_rng(0))
    bad = dataclasses.replace(d, test=Split(d.test.x, d.test.y * np.nan))
    assert run(data=d).best == run(data=bad).best


def test_evolution_starts_when_distinct_trees_run_out():
    # Fresh random trees of exp and log have at most 5 nodes; only breeding goes beyond.
    data = make_data(DEV_LAWS["exponential"], np.random.default_rng(0))
    p = Population(data, Counter(20000), np.random.default_rng(0), operators=("exp", "log"))
    p.run()
    assert any(i.expr.size > 5 for i in p.individuals)


def test_every_kept_formula_obeys_the_hard_rules():
    c = DEV_LAWS["exponential"].constraints
    p = run(constraints=c)
    assert p.individuals
    assert all(c.allows(evaluate(i.expr, c.grid)) for i in [*p.individuals, p.best])


def test_empty_constraints_change_nothing():
    assert run(constraints=Constraints()).history == run().history


def test_constraint_checks_are_charged():
    seen = []
    c = Constraints(hard=("positive",))
    data = make_data(DEV_LAWS["exponential"], np.random.default_rng(0))
    p = Population(data, Counter(3000), np.random.default_rng(0), search=SMALL, constraints=c)
    real = p.counter.predict
    p.counter.predict = lambda e, x: (seen.append(len(x)), real(e, x))[1]
    p.run()
    assert seen.count(50) > 0 and p.counter.spent == 3000


def test_run_ends_when_almost_nothing_is_allowed():
    c = Constraints(hard=("increasing", "decreasing", "positive"))
    p = run(operators=("exp",), budget=1000, constraints=c)
    assert p.counter.spent == 1000


def record(p):
    lines = [f"{t} {to_text(i.expr)}" for t, i in p.history]
    return lines + [to_text(i.expr) for i in p.individuals]


@pytest.mark.parametrize("law, digest", [("logistic", "8a3b0d1a908532b4"), ("hill", "94fc9dbeeb398f5b")])
def test_run_is_unchanged(law, digest, same_rounding):
    p = run(data=make_data(LAWS[law], np.random.default_rng(0)))
    assert p.counter.spent == 5000
    assert hashlib.sha256("\n".join(record(p)).encode()).hexdigest()[:16] == digest


def paused(law="hill"):
    data = make_data(LAWS[law], np.random.default_rng(0))
    return Population(data, Counter(50_000), np.random.default_rng(0), search=SMALL)


def test_rounds_do_not_change_the_search():
    whole, parts = paused(), paused()
    whole.progress = parts.progress = 0.5
    whole.advance(6000)
    for _ in range(60):
        parts.advance(100)
    assert len(whole.individuals) == 30
    assert whole.spent == parts.spent == parts.counter.spent
    assert record(whole) == record(parts)


def test_overspend_is_paid_back():
    p = paused()
    for _ in range(50):
        p.advance(10)
    assert 0 <= p.spent - 500 <= 210


def test_progress_sets_the_penalty():
    p = paused()
    p.advance(500)
    p.progress = 1.0
    i, cfg = p.individuals[0], FitnessConfig()
    assert p._fitness(i) == penalized(i.base, i.expr.size, lambda_at(1.0, cfg), cfg)
