import numpy as np
import pytest

from physlaw import curvature as cv
from physlaw.network import _initial, loss_and_gradient
from physlaw.tasks import LAWS, Split, make_data

X = np.linspace(-1.5, 1.5, 9)
Y = np.sin(2 * X)
P = _initial(np.random.default_rng(0), (1, 4, 1))


def numeric(f, p, h=1e-5):
    return np.stack([(f(p + h * e) - f(p - h * e)) / (2 * h) for e in np.eye(len(p))], axis=-1)


def test_the_curve_and_its_two_derivatives():
    f, d1, d2 = cv.curve(P, X)
    h = 1e-4
    up, down = cv.curve(P, X + h)[0], cv.curve(P, X - h)[0]
    np.testing.assert_allclose(d1, (up - down) / (2 * h), atol=1e-6)
    np.testing.assert_allclose(d2, (up - 2 * f + down) / h**2, atol=1e-5)


def test_jacobians_match_finite_differences():
    np.testing.assert_allclose(cv.jacobian(P, X), numeric(lambda p: cv.curve(p, X)[0], P), atol=1e-7)
    np.testing.assert_allclose(cv.jacobian_bend(P, X), numeric(lambda p: cv.curve(p, X)[2], P), atol=1e-6)


@pytest.mark.parametrize("bend, decay", [(0.0, 0.0), (1e-2, 0.0), (0.0, 1e-2)])
def test_loss_gradient_and_gauss_newton_matrix(bend, decay):
    o = cv.Objective(X, Y, bend, decay)
    loss, gradient, matrix = o.expand(P, "gauss_newton")
    assert loss == pytest.approx(o.loss(P))
    np.testing.assert_allclose(gradient, numeric(o.loss, P), atol=1e-6)
    assert np.linalg.eigvalsh(matrix).min() > -1e-10


def test_newton_uses_the_true_second_derivatives():
    o = cv.Objective(X, Y)
    _, _, matrix = o.expand(P, "newton")
    np.testing.assert_allclose(matrix, numeric(lambda p: loss_and_gradient(p, (1, 4, 1), X, Y)[1], P), atol=1e-6)


@pytest.mark.parametrize("method", cv.METHODS)
def test_every_method_goes_downhill_from_the_same_start(method):
    o = cv.Objective(X, Y)
    path = [P]
    for _, p in zip(range(60), cv.descend(o, P, method)):
        path.append(p)
    assert o.loss(path[-1]) < 0.5 * o.loss(P)
    np.testing.assert_array_equal(path[0], _initial(np.random.default_rng(0), (1, 4, 1)))


def test_curvature_solves_in_few_steps_what_first_derivatives_do_not():
    o = cv.Objective(X, Y)
    after = {}
    for method in ("adam", "gauss_newton"):
        for _, p in zip(range(80), cv.descend(o, P, method)):
            after[method] = o.loss(p)
    assert after["gauss_newton"] < after["adam"] / 100


def test_a_bend_penalty_gives_a_smoother_curve():
    data = make_data(LAWS["exponential"], np.random.default_rng(1), 0.1)
    rough, smooth = (cv.fit(data.train, data.validation, np.random.default_rng(2), bend=b)
                     for b in (0.0, 1.0))
    at = np.linspace(data.train.x.min(), data.train.x.max(), 50)
    assert np.abs(smooth(at)[2]).mean() < np.abs(rough(at)[2]).mean()


def test_the_fitted_curve_is_in_the_units_of_the_data():
    data = make_data(LAWS["exponential"], np.random.default_rng(1))
    at = np.linspace(data.train.x.min(), data.train.x.max(), 50)
    f, d1, d2 = cv.fit(data.train, data.validation, np.random.default_rng(2))(at)
    y = 2.5 * np.exp(-0.6 * at)
    np.testing.assert_allclose(f, y, atol=1e-2)
    np.testing.assert_allclose(d1, -0.6 * y, atol=5e-2)
    np.testing.assert_allclose(d2, 0.36 * y, atol=2e-1)


def test_strength_is_chosen_on_the_validation_points_only():
    data = make_data(LAWS["exponential"], np.random.default_rng(1), 0.1)
    curve, strength = cv.fit_chosen(data.train, data.validation, np.random.default_rng(2), "bend", (0.0, 1e-2))
    errors = {b: np.mean((cv.fit(data.train, data.validation, np.random.default_rng(2), bend=b)(data.validation.x)[0]
                          - data.validation.y) ** 2) for b in (0.0, 1e-2)}
    assert strength == min(errors, key=errors.get)


def test_the_spline_uses_the_points_the_networks_stop_on_too():
    data = make_data(LAWS["exponential"], np.random.default_rng(1), 0.1)
    both = Split(np.r_[data.train.x, data.validation.x], np.r_[data.train.y, data.validation.y])
    empty = Split(np.zeros(0), np.zeros(0))
    at = np.linspace(1, 3, 5)
    np.testing.assert_allclose(cv.spline(data.train, data.validation)(at), cv.spline(both, empty)(at))


def test_true_derivatives():
    x = np.linspace(0.5, 4, 7)
    f, d1, d2 = cv.true_curve(LAWS["power"].expr, x)
    np.testing.assert_allclose(f, 3 * x**1.7)
    np.testing.assert_allclose(d2, 3 * 1.7 * 0.7 * x**-0.3)
