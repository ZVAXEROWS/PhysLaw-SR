import numpy as np
import pytest

from physlaw.expr import ARITY
from physlaw.fingerprint import measure
from physlaw.search_space import LIKELY, UNLIKELY, choose_operators
from physlaw.tasks import DEV_LAWS, Split, make_data


def space(law, noise=0.0, seed=0):
    return choose_operators(measure(make_data(DEV_LAWS[law], np.random.default_rng(seed), noise).train))


@pytest.mark.parametrize("law, verdict, unlikely", [
    ("exponential", "exponential-like", {"log"}),
    ("logarithmic", "logarithm-like", {"exp"}),
    ("power", "power-like", {"exp", "log"}),
    ("polynomial", "quadratic-like", {"exp", "log"}),
    ("logistic", "unclear", set()),
])
def test_verdicts_on_clean_laws(law, verdict, unlikely):
    s = space(law)
    assert s.verdict == verdict
    assert {o for o, w in s.weights.items() if w == UNLIKELY} == unlikely


def test_no_operator_is_ever_removed():
    for law in DEV_LAWS:
        for noise in (0.0, 0.1):
            assert set(space(law, noise).operators) == set(ARITY)


def test_operators_repeat_by_weight():
    s = space("exponential")
    assert s.operators.count("exp") == LIKELY and s.operators.count("log") == UNLIKELY


def test_every_operator_has_a_reason():
    s = space("power")
    assert set(s.reasons) == set(ARITY) and all(s.reasons.values())


def test_unusable_data_is_unclear():
    s = choose_operators(measure(Split(np.linspace(1, 2, 60), np.full(60, 3.0))))
    assert s.verdict == "unclear" and set(s.weights.values()) == {LIKELY}


def test_unclear_searches_exactly_like_phase_1():
    assert space("logistic").operators == tuple(ARITY)
