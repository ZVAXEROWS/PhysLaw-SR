import warnings

import numpy as np
import pytest

from physlaw.expr import X, const, evaluate, get_constants, node, set_constants, skeleton

E = node("mul", const(2.0), node("exp", node("mul", const(-0.5), X)))


def test_evaluate():
    x = np.array([0.0, 1.0])
    np.testing.assert_allclose(evaluate(E, x), 2 * np.exp(-0.5 * x))


def test_constant_has_shape_of_x():
    assert evaluate(const(3.0), np.zeros(4)).shape == (4,)


def test_constants_round_trip():
    np.testing.assert_array_equal(get_constants(E), [2.0, -0.5])
    np.testing.assert_array_equal(get_constants(set_constants(E, [5.0, 6.0])), [5.0, 6.0])


def test_size_and_skeleton():
    assert E.size == 6
    assert skeleton(E) == skeleton(set_constants(E, [9.0, 9.0]))


def test_invalid_domain_is_nan_without_warning():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert np.isnan(evaluate(node("log", X), np.array([-1.0]))).all()


def test_wrong_arity():
    with pytest.raises(ValueError):
        node("exp", X, X)
