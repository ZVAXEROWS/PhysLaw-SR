import numpy as np
import pytest

from physlaw.fingerprint import measure
from physlaw.tasks import DEV_LAWS, Split, make_data


def fp(law, noise=0.0, seed=0):
    return measure(make_data(DEV_LAWS[law], np.random.default_rng(seed), noise).train)


def test_exponential_is_straight_in_x():
    f = fp("exponential")
    assert f.direction == -1 and f.misfit_x < 0.01 < f.misfit_log_x


def test_power_and_log_are_straight_in_log_x():
    p, l = fp("power"), fp("logarithmic")
    assert p.misfit_log_x < 0.01 and p.slope_log_x == pytest.approx(0.7, abs=0.02)
    assert l.misfit_log_x < 0.01 and l.slope_log_x == pytest.approx(-1.0, abs=0.02)


def test_polynomial_turns_with_constant_curvature():
    f = fp("polynomial")
    assert f.direction == 0 and f.misfit_x is None and f.curvature_spread < 0.05


def test_logistic_inflects():
    assert fp("logistic").inflects > 0.2


def test_offset_in_y_changes_nothing():
    t = make_data(DEV_LAWS["exponential"], np.random.default_rng(0)).train
    assert measure(Split(t.x, t.y + 100)).misfit_x == pytest.approx(measure(t).misfit_x, abs=1e-3)


def test_periodicity():
    x = np.linspace(0.5, 5, 60)
    assert measure(Split(x, np.sin(6 * x))).periodicity > 0.5


def test_unsorted_and_repeated_x():
    t = make_data(DEV_LAWS["power"], np.random.default_rng(0)).train
    order = np.random.default_rng(1).permutation(60)
    messy = Split(np.r_[t.x[order], t.x[:5]], np.r_[t.y[order], t.y[:5]])
    assert measure(messy) == measure(t)


def test_non_positive_x():
    x = np.linspace(-2, 2, 40)
    f = measure(Split(x, np.exp(x)))
    assert f.usable and f.misfit_log_x is None and f.misfit_x < 0.01


def test_too_little_to_measure():
    x = np.linspace(1, 2, 60)
    assert not measure(Split(x, np.full(60, 0.1))).usable
    assert not measure(Split(x[:5], x[:5])).usable
