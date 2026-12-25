import numpy as np
import pytest

from physlaw.constraints import Constraints
from physlaw.expr import evaluate
from physlaw.tasks import DEV_LAWS


def test_hard_rules():
    c = Constraints(hard=("positive", "decreasing"))
    assert c.allows(np.array([3.0, 2.0, 1.0]))
    assert not c.allows(np.array([3.0, 2.0, 2.5]))
    assert not c.allows(np.array([1.0, 0.0, -1.0]))


def test_invalid_point_is_rejected_even_without_rules():
    assert not Constraints().allows(np.array([1.0, np.nan]))


def test_rounding_does_not_break_a_flat_stretch():
    assert Constraints(hard=("increasing",)).allows(np.array([0.0, 1.0, 1.0 - 1e-12]))


def test_physics_score():
    assert Constraints().physics_score(np.ones(3)) is None
    s = Constraints(soft=("positive",)).physics_score(np.array([1.0, 1.0, -1.0, -1.0]))
    assert s == 0.5


def test_unknown_rule():
    with pytest.raises(ValueError):
        Constraints(hard=("convex",))


def test_every_development_law_obeys_its_own_constraints():
    for law in DEV_LAWS.values():
        assert law.constraints.allows(evaluate(law.expr, law.constraints.grid))
