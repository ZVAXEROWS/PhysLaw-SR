import numpy as np
import pytest

from physlaw.expr import evaluate
from physlaw.network import NetworkConfig, _initial, loss_and_gradient, train
from physlaw.tasks import LAWS, Split, make_data

SMALL = NetworkConfig(starts=2, max_steps=500)


def data(noise=0.0, law="exp_line"):
    return make_data(LAWS[law], np.random.default_rng([9900, 0]), noise)


def error(net, law="exp_line"):
    x = np.linspace(0.6, 4.0, 200)
    y = evaluate(LAWS[law].expr, x)
    return np.mean((net(x) - y) ** 2) / np.var(y)


@pytest.mark.parametrize("hidden", [(4,), (5, 3), (3, 4, 2)])
def test_gradient_matches_finite_differences(hidden):
    rng = np.random.default_rng(0)
    layers = (1, *hidden, 1)
    p, x, y = _initial(rng, layers), rng.normal(size=9), rng.normal(size=9)
    _, grad = loss_and_gradient(p, layers, x, y)
    step = 1e-6 * np.eye(len(p))
    numeric = [(loss_and_gradient(p + s, layers, x, y)[0]
                - loss_and_gradient(p - s, layers, x, y)[0]) / 2e-6 for s in step]
    np.testing.assert_allclose(grad, numeric, atol=1e-7)


@pytest.mark.parametrize("hidden", [(16,), (8, 8)])
def test_follows_a_clean_curve_closely_enough_for_the_exact_law_to_win(hidden):
    d = data()
    net = train(d.train, d.validation, np.random.default_rng(1), NetworkConfig(hidden=hidden))
    assert error(net) < 1e-6  # the first network experiment reached 6e-6 and failed


def test_early_stopping_uses_the_validation_split():
    d = data(0.2)
    config = NetworkConfig(starts=1)
    stopped = train(d.train, d.validation, np.random.default_rng(1), config)
    own = train(d.train, d.train, np.random.default_rng(1), config)
    v = d.validation
    assert np.mean((stopped(v.x) - v.y) ** 2) < np.mean((own(v.x) - v.y) ** 2)


def test_same_seed_same_network():
    d = data(0.01)
    a, b = (train(d.train, d.validation, np.random.default_rng(3), SMALL)(d.train.x)
            for _ in range(2))
    np.testing.assert_array_equal(a, b)


def test_constant_target_and_single_values():
    x = np.linspace(0.5, 5, 30)
    flat = Split(x, np.full(30, 7.0))
    np.testing.assert_allclose(train(flat, flat, np.random.default_rng(0), SMALL)(x), 7, atol=0.1)


@pytest.mark.parametrize("bad", [dict(hidden=()), dict(hidden=(0,)), dict(starts=0), dict(max_steps=0)])
def test_bad_settings(bad):
    with pytest.raises(ValueError):
        NetworkConfig(**bad)
