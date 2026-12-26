import json

import numpy as np
import pytest

from physlaw.expr import X, const, node
from physlaw.function_error import POINTS, measure, points
from physlaw.tasks import BALANCED_DEV, LAWS, X_EXTRAPOLATE, X_HIGH, X_LOW, make_data

LINE = node("mul", const(2.0), X)  # truth from 1 to 15: range 14 over the whole domain


def test_points_are_fixed_even_and_not_in_any_split():
    x = points()
    assert len(x) == POINTS == 1000 and np.array_equal(x, points())
    assert X_LOW < x[0] and x[-1] < X_EXTRAPOLATE and np.allclose(np.diff(x), np.diff(x)[0])
    d = make_data(LAWS["exp_line"], np.random.default_rng([9900, 0]))
    for s in (d.train, d.holdout, d.validation, d.test):
        assert not set(s.x) & set(x)


def test_measures_of_a_constant_offset():
    m = measure(node("add", LINE, const(0.7)), LINE)
    whole = m["whole"]
    for name in ("mae", "rmse", "max_error"):
        assert whole[name] == pytest.approx(0.7)
    assert whole["accuracy"] == pytest.approx(100 * (1 - 0.7 / np.ptp(2 * points())))
    x = points()
    assert whole["relative_error"] == pytest.approx(np.mean(0.7 / (2 * x)))
    assert whole["relative_points"] == 1000 and whole["invalid_points"] == 0
    assert set(m) == {"whole", "inside", "beyond"}
    assert m["inside"]["points"] == np.sum(x <= X_HIGH) and m["inside"]["points"] + m["beyond"]["points"] == 1000


def test_rmse_and_max_differ_from_mae():
    m = measure(X, LINE)["whole"]
    x = points()
    assert m["mae"] == pytest.approx(x.mean()) and m["max_error"] == pytest.approx(x.max())
    assert m["rmse"] == pytest.approx(np.sqrt(np.mean(x**2)))


def test_relative_error_skips_values_near_zero():
    truth = node("sub", X, const(3.0))  # crosses zero
    m = measure(node("add", truth, const(0.1)), truth)["whole"]
    y = points() - 3
    far = np.abs(y) > 0.01 * np.ptp(y)
    assert 0 < m["relative_points"] == far.sum() < 1000
    assert m["relative_error"] == pytest.approx(np.mean(0.1 / np.abs(y[far])))


def test_accuracy_never_goes_below_zero_but_errors_stay():
    m = measure(node("exp", X), LINE)["whole"]
    assert m["accuracy"] == 0 and m["mae"] > 100


@pytest.mark.parametrize("bad", [None, node("log", node("sub", X, const(1.0))),
                                 node("exp", node("exp", node("mul", X, X)))])
def test_an_equation_without_a_value_somewhere_gets_no_error(bad):
    m = measure(bad, LINE)
    w = m["whole"]
    assert w["mae"] is w["rmse"] is w["max_error"] is w["relative_error"] is None
    assert w["accuracy"] == 0 and w["invalid_points"] > 0
    json.dumps(m, allow_nan=False)


def test_a_formula_valid_only_inside_the_data_keeps_its_inside_errors():
    e = node("log", node("sub", const(5.5), X))
    m = measure(e, LINE)
    assert m["inside"]["mae"] is not None and m["beyond"]["mae"] is None


def test_the_law_itself_is_perfect():
    for law in BALANCED_DEV:
        w = measure(LAWS[law].expr, LAWS[law].expr)["whole"]
        assert w["mae"] == w["max_error"] == 0 and w["accuracy"] == 100
