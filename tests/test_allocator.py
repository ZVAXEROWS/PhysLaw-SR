import math

import numpy as np
import pytest

from physlaw.allocator import favor, split, weights, z_scores


def test_weights_match_the_design_rule():
    e = [math.exp(s) for s in (2, 0, 0, 0, -2)]
    expected = [0.2 / 5 + 0.8 * v / sum(e) for v in e]
    np.testing.assert_allclose(weights(np.array([2.0, 0, 0, 0, -2]), 0.2, 1.0), expected)


def test_equal_scores_give_uniform_weights():
    np.testing.assert_allclose(weights(z_scores([0.7] * 5), 0.2, 0.25), 0.2)


def test_z_scores():
    s = z_scores([0.9, 0.5, 0.5, 0.5, 0.5])
    np.testing.assert_allclose(s, [2, -0.5, -0.5, -0.5, -0.5])


def test_tiny_differences_are_not_inflated():
    w = weights(z_scores([0.9, 0.9001, 0.9, 0.9, 0.9]), 0.2, 1.0)
    np.testing.assert_allclose(w, 0.2, atol=0.01)


def test_empty_population_gets_the_lowest_score():
    s = z_scores([None, 0.9, 0.4, 0.8, 0.7])
    assert s[0] == s[2] == s.min()


def test_all_empty_gives_uniform():
    np.testing.assert_allclose(weights(z_scores([None] * 5), 0.2, 1.0), 0.2)


def test_floor_holds():
    w = weights(z_scores([0.9, 0.1, 0.2, 0.3, 0.4]), 0.2, 0.001)
    assert np.isfinite(w).all() and w.min() >= 0.2 / 5 - 1e-12
    assert w.sum() == pytest.approx(1)


def test_favor():
    np.testing.assert_allclose(favor(0, 5, 0.2), [0.84, 0.04, 0.04, 0.04, 0.04])


def test_split_loses_nothing():
    rng = np.random.default_rng(0)
    for _ in range(100):
        w = rng.dirichlet(np.ones(5))
        parts = split(9_999, w)
        assert sum(parts) == 9_999
        assert all(abs(p - 9_999 * v) < 1 for p, v in zip(parts, w))


def test_advice_overturns_a_clear_leader_only_above_the_threshold():
    scores = np.array([2, -0.5, -0.5, -0.5, -0.5])
    advice = np.array([-1.0, 1, 0, 0, 0])
    below = weights(scores, 0.2, 1.0, 1.2, advice)
    above = weights(scores, 0.2, 1.0, 1.3, advice)
    assert below[0] > below[1] and above[0] < above[1]
