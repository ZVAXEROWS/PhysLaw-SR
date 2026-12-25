import numpy as np

from physlaw.network import Network, loss_and_gradient, train_network


def test_gradient_matches_finite_differences():
    rng = np.random.default_rng(0)
    net = Network.random(rng, hidden=4)
    x, y = rng.normal(size=10), rng.normal(size=10)
    p = net.params
    _, grad = loss_and_gradient(p, x, y)
    numeric = np.empty_like(p)
    for i in range(len(p)):
        step = np.zeros_like(p)
        step[i] = 1e-6
        up, down = (loss_and_gradient(p + s, x, y)[0] for s in (step, -step))
        numeric[i] = (up - down) / 2e-6
    np.testing.assert_allclose(grad, numeric, atol=1e-7)


def test_learns_a_clean_curve():
    x = np.linspace(0.5, 5, 60)
    y = 100 + 30 * np.exp(-0.6 * x)
    net = train_network(x, y, np.random.default_rng(0))
    assert np.mean((net.predict(x) - y) ** 2) / np.var(y) < 1e-3


def test_smooths_noise():
    rng = np.random.default_rng(1)
    x = np.linspace(0.5, 5, 60)
    clean = 3 * x**1.7
    noisy = clean + rng.normal(0, 0.2 * clean.std(), 60)
    net = train_network(x, noisy, rng)
    assert np.mean((net.predict(x) - clean) ** 2) < 0.5 * np.mean((noisy - clean) ** 2)


def test_same_seed_same_network():
    x = np.linspace(0.5, 5, 60)
    a, b = (train_network(x, np.log(x), np.random.default_rng(3)).params for _ in range(2))
    np.testing.assert_array_equal(a, b)


def test_constant_target():
    x = np.linspace(0.5, 5, 60)
    net = train_network(x, np.full(60, 7.0), np.random.default_rng(0))
    np.testing.assert_allclose(net.predict(x), 7.0, atol=0.1)
