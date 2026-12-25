from collections import Counter as Counts

import numpy as np
import pytest

from physlaw.expr import ARITY, X, const, node, skeleton
from physlaw.families import (
    FAMILIES,
    FamilyPopulation,
    core,
    family_operators,
    family_tree,
    in_family,
)
from physlaw.fitness import Counter
from physlaw.population import SearchConfig, subtrees
from physlaw.tasks import HARD_LAWS, make_data

LINE = node("add", node("mul", const(2.0), X), const(1.0))


def population(family="exponential", budget=50_000):
    data = make_data(HARD_LAWS["hill"], np.random.default_rng(0))
    return FamilyPopulation(
        family,
        data,
        Counter(budget),
        np.random.default_rng(0),
        search=SearchConfig(population_size=30),
    )


@pytest.mark.parametrize("family", FAMILIES)
def test_every_family_tree_is_in_its_family(family):
    rng = np.random.default_rng(0)
    assert in_family(family, core(family, rng))
    for _ in range(200):
        e = family_tree(family, rng, tuple(ARITY), 30)
        assert in_family(family, e) and e.size <= 30


def test_plain_line_is_in_no_family():
    assert not any(in_family(f, LINE) for f in FAMILIES)


def test_family_without_x_does_not_count():
    two = const(2.0)
    for e in (node("exp", two), node("log", two), node("pow", two, two)):
        assert not any(in_family(f, node("add", X, e)) for f in FAMILIES)


@pytest.mark.parametrize("family", FAMILIES)
def test_filling_uses_the_family(family):
    p = population(family)
    p.advance(300)
    assert p.individuals and all(in_family(family, i.expr) for i in p.individuals)


def test_reinjection_adds_the_family_back():
    p = population()
    while p._filling():
        p.advance(100)
    p.individuals, p._index = [], {}
    e = X
    while len(p.individuals) < 30:  # sums of x and constants are outside every family
        e = node("add", e, const(1.0)) if e.size < 25 else node("sub", X, node("add", X, X))
        while skeleton(e) in p._index:
            e = node("sub", e, X)
        assert p._add(e)
    assert not any(in_family("exponential", i.expr) for i in p.individuals)
    before = p.spent, p.counter.spent
    p.reinject(5)
    assert any(in_family("exponential", i.expr) for i in p.individuals)
    assert len(p.individuals) == 30
    assert p._index == {skeleton(i.expr): n for n, i in enumerate(p.individuals)}
    assert p.spent - before[0] == p.counter.spent - before[1] > 0


def test_reinjection_waits_until_the_population_is_full():
    p = population()
    p.advance(100)
    before = list(p.individuals)
    p.reinject(5)
    assert p.individuals == before


def test_unknown_family_is_rejected():
    with pytest.raises(ValueError):
        population("cubic")


def test_family_operators():
    own = {
        "exponential": {"exp"},
        "power": {"pow"},
        "logarithmic": {"log"},
        "polynomial": set(),
        "logistic": {"exp"},
    }
    for family, special in own.items():
        likely = {"add", "sub", "mul", "div"} | special
        expected = {op: 10 if op in likely else 1 for op in ARITY}
        assert Counts(family_operators(family)) == expected


def test_unknown_family_has_no_operators():
    with pytest.raises(ValueError):
        family_operators("cubic")


def test_own_operators_make_foreign_ones_rarer():
    def exps(operators):
        rng = np.random.default_rng(0)
        trees = (family_tree("logarithmic", rng, operators, 30) for _ in range(500))
        return sum(n.op == "exp" for e in trees for n in subtrees(e))

    assert 0 < exps(family_operators("logarithmic")) < exps(tuple(ARITY)) / 3
