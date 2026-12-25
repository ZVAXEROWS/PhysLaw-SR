import dataclasses

import numpy as np

from physlaw.fitness import Counter
from physlaw.population import Population, SearchConfig
from physlaw.tasks import DEV_LAWS, Data, Split, make_data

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
