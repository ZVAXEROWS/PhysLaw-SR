import math

import numpy as np
import pytest

from physlaw.expr import X
from physlaw.fitness import (
    BudgetExhausted,
    Counter,
    FitnessConfig,
    accuracy,
    base_score,
    lambda_at,
    nmse,
    penalized,
    y_scale,
)
from physlaw.tasks import Split

CFG = FitnessConfig()


def test_counter_stops_exactly_at_limit():
    c = Counter(2)
    c.predict(X, np.ones(3))
    c.predict(X, np.ones(3))
    with pytest.raises(BudgetExhausted):
        c.predict(X, np.ones(3))
    assert c.spent == 2 and c.fraction == 1.0


def test_accuracy_scale():
    assert accuracy(1.0) == 0.0
    assert accuracy(1e-4) == pytest.approx(0.5)
    assert accuracy(0.0) == 1.0
    assert accuracy(float("inf")) == 0.0


def test_nonfinite_prediction_is_infinite_error():
    assert nmse(np.array([np.nan, 1.0]), np.ones(2), 1.0) == float("inf")


def test_constant_target_is_finite():
    s = Split(np.arange(3.0), np.full(3, 7.0))
    assert y_scale(s) == 1.0


def test_lambda_decays():
    assert lambda_at(0.0, CFG) == pytest.approx(CFG.lambda0)
    assert lambda_at(1.0, CFG) == pytest.approx(CFG.lambda0 * math.exp(-CFG.decay))


def test_penalized_is_bounded_and_prefers_small():
    assert penalized(0.0, 30, 0.2, CFG) == 0.0
    assert penalized(0.9, 5, 0.05, CFG) > penalized(0.9, 9, 0.05, CFG)


def test_constant_target_with_rounding_noise_in_variance():
    s = Split(np.arange(60.0), np.full(60, 0.1))
    assert y_scale(s) == 1.0


def test_physics_joins_only_when_present():
    assert base_score(1.0, 1.0, CFG) == pytest.approx(1.0)
    assert base_score(1.0, 1.0, CFG, physics=0.0) == pytest.approx(0.9)
    assert base_score(1.0, 1.0, CFG, physics=1.0) == pytest.approx(1.0)
