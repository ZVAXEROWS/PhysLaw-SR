import math

import numpy as np
import pytest

from physlaw import recovery
from physlaw.expr import X, const, node
from physlaw.recovery import Undecided, is_recovered
from physlaw.tasks import DEV_LAWS, HARD_LAWS, make_data

C = const


def check(name, e):
    law = DEV_LAWS[name]
    return is_recovered(e, law, make_data(law, np.random.default_rng(0)).test)


def test_every_law_matches_itself():
    assert all(check(n, law.expr) for n, law in DEV_LAWS.items())


def test_exponential_with_constant_inside():
    e = node("exp", node("add", C(math.log(2.5)), node("mul", C(-0.6), X)))
    assert check("exponential", e)


def test_exponential_as_power_of_constant():
    assert check("exponential", node("mul", C(2.5), node("pow", C(math.exp(-0.6)), X)))


def test_log_with_scaled_argument():
    e = node("mul", C(2.3), node("log", node("mul", C(math.exp(1.2 / 2.3)), X)))
    assert check("logarithmic", e)


def test_power_as_constant_to_a_log():
    # Found by the search: 5.47 ** log(1.91 x)
    e = node("pow", C(math.exp(1.7)), node("log", node("mul", C(3 ** (1 / 1.7)), X)))
    assert check("power", e)


def test_polynomial_horner_form():
    e = node("add", C(1.0), node("mul", X, node("add", C(-2.0), node("mul", C(0.5), X))))
    assert check("polynomial", e)


def test_logistic_rescaled():
    # 0.2 / (0.05 + exp(-1.5 x))
    e = node("div", C(0.2), node("add", C(0.05), node("exp", node("mul", C(-1.5), X))))
    assert check("logistic", e)


def test_logistic_as_constant_minus_fraction():
    # 4 - 80 / (20 + exp(1.5 x))
    den = node("add", C(20.0), node("exp", node("mul", C(1.5), X)))
    assert check("logistic", node("sub", C(4.0), node("div", C(80.0), den)))


def test_constant_tolerance():
    assert check("power", node("mul", C(3.01), node("pow", X, C(1.7))))
    assert not check("power", node("mul", C(3.1), node("pow", X, C(1.7))))


def test_accurate_but_wrong_form_is_rejected():
    e = node("add", DEV_LAWS["power"].expr, node("mul", C(0.5), node("log", X)))
    assert not check("power", e)


def test_invalid_expression_is_rejected():
    assert not check("power", node("log", C(-1.0)))


def test_logistic_as_power_of_constant():
    # Found by the search: 0.2 / (0.22313**x + 0.05)
    e = node("div", C(0.2), node("add", node("pow", C(math.exp(-1.5)), X), C(0.05)))
    assert check("logistic", e)


def test_logistic_with_wrong_midpoint_is_rejected():
    # 4 / (1 + 23 exp(-1.5 x)) is close to the law on the test points
    den = node("add", C(1.0), node("mul", C(23.0), node("exp", node("mul", C(-1.5), X))))
    assert not check("logistic", node("div", C(4.0), den))


def test_logistic_with_wrong_midpoint_and_scaled_form_is_rejected():
    e = node("div", C(4 / 23), node("add", C(1 / 23), node("exp", node("mul", C(-1.5), X))))
    assert not check("logistic", e)


def test_logistic_split_over_two_equal_exponentials():
    # Found by the search: the two rates differ by about one part in a million
    def part(c, rate):
        return node("mul", C(c), node("exp", node("mul", C(rate), X)))

    den = node("add", C(0.25), node("sub", part(9.0, -1.499999), part(4.0, -1.500001)))
    assert check("logistic", node("div", C(1.0), den))


def test_logistic_as_sum_to_the_minus_one():
    # Found by the search, with a fitted exponent that is not exactly -1
    total = node("add", node("div", C(5.0), node("exp", node("div", X, C(2 / 3)))), C(0.25))
    assert check("logistic", node("pow", total, C(-0.9999999)))


def test_logistic_raised_to_almost_one():
    # Found by the search: (4 exp(x) / (exp(x) + 20 / exp(x) ** 0.5)) ** log(2.71828)
    grow = node("exp", X)
    den = node("add", grow, node("div", C(20.0), node("pow", grow, C(0.5))))
    ratio = node("div", node("mul", C(4.0), grow), den)
    assert check("logistic", node("pow", ratio, node("log", C(2.71828))))


def plus(name, *extra):
    return node("add", DEV_LAWS[name].expr, *extra)


def scaled_exp(c, rate):
    return node("mul", C(c), node("exp", node("mul", C(rate), X)))


def test_tiny_leftover_inside_a_function():
    # Found by the search: log((1.68496 x)**2.3 - 3.69e-15)
    inner = node("pow", node("mul", X, C(math.exp(1.2 / 2.3))), C(2.3))
    assert check("logarithmic", node("log", node("sub", inner, C(3.69e-15))))


def test_constant_part_that_overflows_to_zero():
    # NumPy gives 0.5 ** (1 / 0) = 0, so the expression is the law
    assert check("power", plus("power", node("pow", C(0.5), node("div", C(1.0), C(0.0)))))
    tower = node("exp", node("exp", node("exp", C(5.0))))
    assert check("power", plus("power", node("exp", node("sub", C(0.0), tower))))


def test_symbolic_failure_is_undecided_not_a_crash(monkeypatch):
    def fail(*_):
        raise KeyError("ComplexInfinity")

    monkeypatch.setattr(recovery, "_normal", fail)
    with pytest.raises(Undecided):
        check("power", DEV_LAWS["power"].expr)


def test_slow_simplification_is_undecided(monkeypatch):
    def hang(*_):
        while True:
            pass

    monkeypatch.setattr(recovery, "_normal", hang)
    monkeypatch.setattr(recovery, "TIME_LIMIT_S", 0.2)
    with pytest.raises(Undecided):
        check("power", DEV_LAWS["power"].expr)


def test_large_terms_that_nearly_cancel_are_not_simplified_away():
    x_term = node("sub", node("pow", X, C(1.0005)), X)
    assert not check("power", plus("power", node("mul", C(500.0), x_term)))
    growth = node("sub", node("exp", node("mul", C(1e-5), X)), C(1.0))
    assert not check("power", plus("power", node("mul", C(5e4), growth)))
    decay = node("sub", scaled_exp(1000.0, -0.60005), scaled_exp(1000.0, -0.6))
    assert not check("exponential", plus("exponential", decay))


def test_every_hard_law_matches_itself():
    for law in HARD_LAWS.values():
        assert is_recovered(law.expr, law, make_data(law, np.random.default_rng(0)).test)


def test_wrong_constants_keep_the_structure_but_a_wrong_sign_does_not():
    law = DEV_LAWS["exponential"]
    test = make_data(law, np.random.default_rng(0)).test
    assert recovery.same_structure(scaled_exp(7.0, -0.2), law, test)
    assert not is_recovered(scaled_exp(7.0, -0.2), law, test)
    assert not recovery.same_structure(scaled_exp(7.0, 0.2), law, test)
    assert not recovery.same_structure(DEV_LAWS["polynomial"].expr, law, test)
