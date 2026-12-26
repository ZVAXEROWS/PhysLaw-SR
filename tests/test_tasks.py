import numpy as np
import pytest

from physlaw.expr import evaluate
from physlaw.families import FAMILIES, in_family
from physlaw.tasks import BALANCED_DEV, BALANCED_TEST, CANDIDATES, DEV_LAWS, HARD_LAWS, LAWS, USED, make_data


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


CANDIDATE_FORMULAS = {
    "exponential": {
        "exp_two_rates": lambda x: 3 * np.exp(-0.4 * x) - 3 * np.exp(-2 * x),
        "exp_line": lambda x: 4 * np.exp(-x) + 0.5 * x,
        "exp_bell": lambda x: 3 * np.exp(-0.5 * (x - 2.5) ** 2),
        "exp_growth_line": lambda x: 2 * np.exp(0.3 * x) - 3 * x,
        "exp_times_x": lambda x: 4 * x * np.exp(-0.7 * x),
        "exp_square": lambda x: 5 * np.exp(-0.8 * x) + 0.1 * x**2,
        "exp_saturating": lambda x: 4 - 3 * np.exp(-0.5 * x**2),
    },
    "power": {
        "pow_root_line": lambda x: 4 * x**0.5 - 0.8 * x,
        "pow_inverse_line": lambda x: 3 * x**-0.6 + 0.5 * x,
        "pow_hill": lambda x: 6 * x**1.3 / (3 + x**1.3),
        "pow_decay": lambda x: 5 / (1 + x**1.5),
        "pow_two": lambda x: x**2.4 - 3 * x**1.5,
        "pow_offset": lambda x: 5 - 3 * x**-0.7,
        "pow_x_over": lambda x: 4 * x / (2 + x**1.6),
        "pow_times_line": lambda x: 0.5 * x**1.5 * (5 - x),
        "pow_up_and_down": lambda x: 2 * x**0.6 + 3 * x**-1.4,
        "pow_minus_line": lambda x: 0.4 * x**2.3 - x,
    },
    "logarithmic": {
        "log_square": lambda x: 0.5 * x**2 + 3 * np.log(x),
        "log_line": lambda x: 4 * np.log(x) - x,
        "log_squared_line": lambda x: 2 * np.log(x) ** 2 + x,
        "log_ratio": lambda x: 5 * np.log(x) / (1 + x),
        "log_of_square": lambda x: 3 * np.log(1 + x**2),
        "log_times_line": lambda x: (x - 3) * np.log(x),
        "log_over_square": lambda x: 4 * np.log(x) / (2 + x**2),
        "log_over_x_line": lambda x: 2 * np.log(x) / x + x,
        "log_x_log_x": lambda x: x * np.log(x) - 2 * x + 3,
    },
    "polynomial": {
        "poly_cubic": lambda x: 0.2 * x**3 - 1.5 * x**2 + 3 * x,
        "poly_factored_offset": lambda x: 0.3 * x**2 * (x - 5) + 2,
        "poly_quartic": lambda x: 0.05 * x**4 - x**2 + 3,
        "poly_three_roots": lambda x: 0.3 * (x - 1) * (x - 3) * (x - 5),
        "poly_two_factors": lambda x: 0.2 * (x**2 - 4) * (x - 3),
        "poly_cubic_line": lambda x: 0.1 * x**3 - x + 2,
        "poly_quartic_cubic": lambda x: 0.05 * x**4 - 0.3 * x**3 + 2,
        "poly_factored_line": lambda x: 0.2 * x**2 * (4 - x) + x,
        "poly_quintic": lambda x: 0.02 * x**5 - 0.4 * x**3 + 3 * x,
    },
    "logistic": {
        "logistic_line": lambda x: 3 / (1 + 15 * np.exp(-2 * x)) + 0.4 * x,
        "logistic_square": lambda x: 5 / (1 + 30 * np.exp(-1.2 * x)) - 0.1 * x**2,
        "logistic_times_x": lambda x: 2 * x / (1 + 10 * np.exp(-x)),
        "logistic_falling": lambda x: 1 + 4 / (1 + 0.02 * np.exp(1.5 * x)),
        "logistic_offset": lambda x: 6 / (2 + 9 * np.exp(-1.8 * x)) + 1,
        "logistic_peak": lambda x: x**2 / (1 + 0.05 * np.exp(1.3 * x)),
        "logistic_x_below": lambda x: 8 / (x + 12 * np.exp(-1.5 * x)),
        "logistic_square_below": lambda x: 8 / (x**2 + 12 * np.exp(-x)),
        "logistic_line_below": lambda x: 6 / (1 + x + 0.1 * np.exp(x)),
        "logistic_line_above": lambda x: (6 - x) / (1 + 15 * np.exp(-2 * x)),
        "logistic_x_falling": lambda x: 4 * x / (1 + 0.05 * np.exp(1.2 * x)),
    },
}


def test_candidates_have_the_approved_formulas_in_the_approved_order():
    x = np.linspace(0.5, 7.5, 50)
    assert {f: [law.name for law in laws] for f, laws in CANDIDATES.items()} == {
        f: list(laws) for f, laws in CANDIDATE_FORMULAS.items()
    }
    for family, laws in CANDIDATES.items():
        for law in laws:
            y = CANDIDATE_FORMULAS[family][law.name](x)
            np.testing.assert_allclose(evaluate(law.expr, x), y, atol=1e-12, err_msg=law.name)
            assert LAWS[law.name] is law


def test_each_candidate_shows_only_its_own_family():
    allowed = {"polynomial"}  # any law may use x·x
    for family, laws in CANDIDATES.items():
        # The logistic shape is built from an exponential.
        others = allowed | {family} | ({"exponential"} if family == "logistic" else set())
        for law in laws:
            shown = {f for f in FAMILIES if in_family(f, law.expr)}
            assert family in shown and shown <= others, (law.name, shown)


def test_used_laws_are_the_ones_from_earlier_phases():
    assert USED == {"exp_two_rates", "exp_line", "exp_bell", "log_square"}


@pytest.mark.parametrize("laws", [BALANCED_DEV, BALANCED_TEST])
def test_balanced_laws_are_two_per_family(laws):
    assert list(laws.values()) == [f for f in FAMILIES for _ in range(2)]
    for name, family in laws.items():
        assert LAWS[name] in CANDIDATES[family]


def test_test_laws_are_new():
    assert not BALANCED_TEST.keys() & (BALANCED_DEV.keys() | USED | HARD_LAWS.keys())
