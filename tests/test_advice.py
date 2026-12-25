import json
from dataclasses import asdict, dataclass, replace

import numpy as np
import pytest

from physlaw.advice import Evidence, Residuals, gather, rule_advice
from physlaw.expr import Node, X, const, evaluate, node
from physlaw.families import FAMILIES
from physlaw.fingerprint import Fingerprint
from physlaw.population import Individual
from physlaw.portfolio import Portfolio
from physlaw.tasks import HARD_LAWS, Split, make_data

DATA = make_data(HARD_LAWS["power_log"], np.random.default_rng(0), 0.01)


@dataclass
class Stub:
    family: str
    best: Individual | None


def stubs(*formulas: Node | None) -> list[Stub]:
    return [
        Stub(f, None if e is None else Individual(e, 0.123456, 0.654321))
        for f, e in zip(FAMILIES, formulas)
    ]


def zero_split(offsets) -> Split:
    """With the formula 0 the residuals are exactly the given values."""
    return Split(np.linspace(0.5, 5, len(offsets)), np.asarray(offsets, dtype=float))


def evidence(*correlations) -> Evidence:
    residuals = tuple(
        Residuals(f, None if r is None else (0.0,) * 12, r, None if r is None else 0)
        for f, r in zip(FAMILIES, correlations)
    )
    return Evidence(residuals, None)


FIVE = stubs(X, const(1.0), node("log", X), node("mul", X, X), None)


def test_scale_of_residuals_is_invisible():
    r = np.random.default_rng(1).normal(size=60)
    a = gather(zero_split(r), stubs(*[const(0.0)] * 5)).residuals
    b = gather(zero_split(1000 * r), stubs(*[const(0.0)] * 5)).residuals
    assert a == b


def test_averages_are_in_units_of_the_spread_from_low_to_high_x():
    r = gather(zero_split(np.repeat([3.0, -3.0], 30)), stubs(*[const(0.0)] * 5)).residuals[0]
    assert r.averages == (1.0,) * 6 + (-1.0,) * 6
    assert r.sign_changes == 1
    assert r.neighbor_correlation == pytest.approx((58 - 1) / 60, abs=1e-3)


def test_alternating_residuals_are_negatively_correlated():
    r = gather(zero_split(np.tile([1.0, -1.0], 30)), stubs(*[const(0.0)] * 5)).residuals[0]
    assert r.neighbor_correlation == pytest.approx(-59 / 60, abs=1e-3) and r.sign_changes == 59


def test_order_of_the_points_does_not_matter():
    p = np.random.default_rng(2).permutation(60)
    t = DATA.train
    assert gather(Split(t.x[p], t.y[p]), FIVE) == gather(t, FIVE)


def test_only_the_agreed_fields_are_sent():
    sent = asdict(gather(DATA.train, FIVE))
    assert set(sent) == {"residuals", "shape"}
    for r in sent["residuals"]:
        assert set(r) == {"family", "averages", "neighbor_correlation", "sign_changes"}
    assert set(sent["shape"]) == {
        "direction", "misfit_x", "misfit_log_x", "slope_log_x", "curvature_spread"
    }


def test_fitness_and_formulas_cannot_leak():
    text = json.dumps(asdict(gather(DATA.train, FIVE)))
    assert "0.1234" not in text and "0.6543" not in text and "log(x" not in text
    better = [replace_fitness(s) for s in FIVE]
    assert gather(DATA.train, better) == gather(DATA.train, FIVE)


def replace_fitness(s: Stub) -> Stub:
    return Stub(s.family, s.best and replace(s.best, base=0.9, val_fitness=0.99))


def test_missing_formula_and_zero_residuals_give_valid_json():
    x = DATA.train.x
    e = gather(Split(x, x.copy()), FIVE)
    json.dumps(asdict(e), allow_nan=False)
    assert e.residuals[0].averages == (0.0,) * 12
    assert e.residuals[0].neighbor_correlation == 0 and e.residuals[0].sign_changes == 0
    assert e.residuals[4] == Residuals("logistic", None, None, None)


def test_formula_without_finite_values_counts_as_missing():
    bad = node("log", node("sub", const(0.0), X))
    assert not np.isfinite(evaluate(bad, DATA.train.x)).any()
    assert gather(DATA.train, stubs(bad, X, X, X, X)).residuals[0].averages is None


def test_huge_residuals_do_not_overflow():
    e = gather(zero_split(np.full(60, 1e200)), stubs(*[const(0.0)] * 5))
    assert e.residuals[0].averages == (1.0,) * 12


def test_unusable_shape_is_unclear(monkeypatch):
    monkeypatch.setattr("physlaw.advice.measure", lambda t: Fingerprint(usable=False))
    assert gather(DATA.train, FIVE).shape is None


def test_infinite_curvature_spread_stays_valid_json(monkeypatch):
    f = Fingerprint(usable=True, curvature_spread=float("inf"))
    monkeypatch.setattr("physlaw.advice.measure", lambda t: f)
    e = gather(DATA.train, FIVE)
    assert e.shape["curvature_spread"] is None
    json.dumps(asdict(e), allow_nan=False)


def test_real_populations_work():
    p = Portfolio(DATA, 5_000, 0, lambda f: np.full(5, 0.2), own_operators=True)
    p.run()
    e = gather(DATA.train, p.populations)
    assert [r.family for r in e.residuals] == list(FAMILIES)
    json.dumps(asdict(e), allow_nan=False)


def test_rule_favors_the_least_structure():
    a = rule_advice(evidence(0.0, 0.25, 0.5, 0.75, 1.0))
    np.testing.assert_allclose(a, [1, 0.5, 0, -0.5, -1])


def test_rule_cuts_negative_correlations():
    np.testing.assert_allclose(rule_advice(evidence(-0.9, 0.0, 0.5, 0.5, 0.5)), [1, 1, -1, -1, -1])


def test_rule_is_silent_when_the_range_is_small():
    np.testing.assert_array_equal(rule_advice(evidence(0.50, 0.55, 0.59, 0.5, 0.5)), 0)
    assert rule_advice(evidence(0.5, 0.6, 0.5, 0.5, 0.5)).any()


def test_rule_gives_a_missing_formula_the_lowest_advice():
    np.testing.assert_allclose(rule_advice(evidence(None, 0.0, 0.8, 0.4, 0.4)), [-1, 1, -1, 0, 0])
    np.testing.assert_array_equal(rule_advice(evidence(None, 0.5, 0.5, 0.5, 0.5)), 0)
    np.testing.assert_array_equal(rule_advice(evidence(*[None] * 5)), 0)
