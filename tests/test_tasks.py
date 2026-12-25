import numpy as np

from physlaw.expr import evaluate
from physlaw.tasks import DEV_LAWS, HARD_LAWS, make_data


def test_split_sizes_and_ranges():
    d = make_data(DEV_LAWS["power"], np.random.default_rng(0))
    assert [len(s.x) for s in (d.train, d.holdout, d.validation, d.test)] == [60, 20, 20, 80]
    assert d.holdout.x.min() > max(d.train.x.max(), d.validation.x.max())
    assert (d.test.x > 5).sum() == 40


def test_same_seed_same_data():
    a, b = (make_data(DEV_LAWS["power"], np.random.default_rng(1), 0.1) for _ in range(2))
    np.testing.assert_array_equal(a.train.y, b.train.y)


def test_test_split_is_clean():
    law = DEV_LAWS["power"]
    d = make_data(law, np.random.default_rng(2), noise=0.1)
    np.testing.assert_allclose(d.test.y, evaluate(law.expr, d.test.x))
    assert not np.allclose(d.train.y, evaluate(law.expr, d.train.x))


def test_all_five_laws():
    assert set(DEV_LAWS) == {"exponential", "power", "logarithmic", "polynomial", "logistic"}


def test_hard_laws_have_the_approved_formulas():
    x = np.array([0.5, 2.0, 7.5])
    expected = {
        "power_log": 0.5 * x**2 + 3 * np.log(x),
        "hill": 5 * x**2 / (4 + x**2),
        "gaussian": 3 * np.exp(-0.5 * (x - 2.5) ** 2),
        "two_exponentials": 3 * np.exp(-0.4 * x) - 3 * np.exp(-2 * x),
        "logistic": 4 / (1 + 20 * np.exp(-1.5 * x)),
        "exponential_linear": 4 * np.exp(-x) + 0.5 * x,
    }
    assert set(HARD_LAWS) == set(expected)
    for name, y in expected.items():
        np.testing.assert_allclose(evaluate(HARD_LAWS[name].expr, x), y)


def test_hard_laws_have_the_approved_rules_and_obey_them():
    rules = {name: law.constraints.hard for name, law in HARD_LAWS.items()}
    assert rules == {
        "power_log": ("increasing",),
        "hill": ("positive", "increasing"),
        "gaussian": ("positive",),
        "two_exponentials": ("positive",),
        "logistic": ("positive", "increasing"),
        "exponential_linear": ("positive",),
    }
    for law in HARD_LAWS.values():
        assert law.constraints.allows(evaluate(law.expr, law.constraints.grid))
