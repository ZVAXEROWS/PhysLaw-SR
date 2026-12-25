import numpy as np
import pytest

from physlaw.expr import X, const, get_constants, node, set_constants
from physlaw.fitness import BudgetExhausted, Counter
from physlaw.fitting import fit_constants
from physlaw.tasks import DEV_LAWS, Split, make_data

X_TRAIN = np.linspace(0.5, 4, 30)
TRAIN = Split(X_TRAIN, 2.5 * np.exp(-0.6 * X_TRAIN))


def exp_law(a, b):
    return node("mul", const(a), node("exp", node("mul", const(b), X)))


def test_recovers_constants():
    fitted, err = fit_constants(exp_law(1.0, -0.1), TRAIN, Counter(1000), max_evals=200)
    np.testing.assert_allclose(get_constants(fitted), [2.5, -0.6], rtol=1e-3)
    assert err < 1e-6


def test_respects_max_evals():
    c = Counter(1000)
    fit_constants(exp_law(1.0, -0.1), TRAIN, c, max_evals=10)
    assert c.spent <= 10


def test_no_constants_costs_one():
    c = Counter(10)
    fitted, _ = fit_constants(X, TRAIN, c)
    assert fitted == X and c.spent == 1


def test_invalid_start():
    c = Counter(10)
    _, err = fit_constants(node("log", const(-1.0)), TRAIN, c)
    assert err == float("inf") and c.spent == 1


def test_budget_exhaustion_propagates():
    with pytest.raises(BudgetExhausted):
        fit_constants(exp_law(1.0, -0.1), TRAIN, Counter(3))


def test_default_budget_finishes_the_logistic_from_most_starts():
    law = DEV_LAWS["logistic"]
    train = make_data(law, np.random.default_rng(0)).train
    rng = np.random.default_rng(1)
    solved = 0
    for _ in range(20):
        start = set_constants(law.expr, rng.uniform(-3, 3, 4))
        solved += fit_constants(start, train, Counter(1000))[1] < 1e-8
    assert solved >= 14
