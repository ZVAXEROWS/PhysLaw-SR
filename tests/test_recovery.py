import math

import numpy as np

from physlaw.expr import X, const, node
from physlaw.recovery import is_recovered
from physlaw.tasks import DEV_LAWS, make_data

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
