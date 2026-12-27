"""A one-layer tanh network whose own derivatives are known, trained with or without curvature.

Two different second derivatives appear here (docs/second-order-plan.md):
by the weights, in the Gauss-Newton and Newton steps, and by the input, in the penalty on f''.
The parameters are laid out like those of physlaw.network with one hidden layer.
"""

from collections.abc import Callable, Iterator
from dataclasses import dataclass
from time import process_time

import numpy as np
import sympy as sp
from scipy.interpolate import make_smoothing_spline
from scipy.linalg import LinAlgError, cho_factor, cho_solve

from physlaw.expr import Node
from physlaw.network import _initial
from physlaw.recovery import _to_sympy
from physlaw.tasks import Split

HIDDEN = 16
METHODS = ("adam", "gauss_newton", "newton")
LEARNING_RATE = 0.01
BEND_POINTS = 100  # where the penalty looks at f''
STRENGTHS = (0.0, 1e-7, 1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1)

Values = tuple[np.ndarray, np.ndarray, np.ndarray]  # f, f', f''
Curve = Callable[[np.ndarray], Values]


def _parts(p: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    h = (len(p) - 1) // 3
    return p[:h], p[h : 2 * h], p[2 * h : 3 * h], p[-1]


def _units(p: np.ndarray, x: np.ndarray):
    """tanh and its first two derivatives, for every point and unit."""
    w, b, _, _ = _parts(p)
    t = np.tanh(np.multiply.outer(x, w) + b)
    s = 1 - t**2
    return t, s, -2 * t * s


def curve(p: np.ndarray, x: np.ndarray) -> Values:
    w, _, v, c = _parts(p)
    t, s, k = _units(p, x)
    return t @ v + c, s @ (v * w), k @ (v * w**2)


def jacobian(p: np.ndarray, x: np.ndarray) -> np.ndarray:
    """f by the weights, one row per point."""
    _, _, v, _ = _parts(p)
    t, s, _ = _units(p, x)
    return np.hstack([s * v * x[:, None], s * v, t, np.ones((len(x), 1))])


def jacobian_bend(p: np.ndarray, x: np.ndarray) -> np.ndarray:
    """f'' by the weights, one row per point."""
    w, _, v, _ = _parts(p)
    t, s, k = _units(p, x)
    third = s * (6 * t**2 - 2)
    return np.hstack([v * (2 * w * k + w**2 * third * x[:, None]), v * w**2 * third, w**2 * k,
                      np.zeros((len(x), 1))])


@dataclass(frozen=True)
class Objective:
    """mean (f - y)² + bend · mean f''² + decay · sum of squared weights (not biases)."""

    x: np.ndarray
    y: np.ndarray
    bend: float = 0.0
    decay: float = 0.0

    def loss(self, p: np.ndarray) -> float:
        with np.errstate(all="ignore"):
            return float(np.sum(self._residuals(p) ** 2))

    def _grid(self) -> np.ndarray:
        return np.linspace(self.x.min(), self.x.max(), BEND_POINTS)

    @staticmethod
    def _decayed(p: np.ndarray) -> np.ndarray:
        h = (len(p) - 1) // 3
        return np.r_[np.arange(h), np.arange(2 * h, 3 * h)]

    def _residuals(self, p: np.ndarray) -> np.ndarray:
        parts = [(curve(p, self.x)[0] - self.y) / np.sqrt(len(self.x))]
        if self.bend:
            parts.append(np.sqrt(self.bend / BEND_POINTS) * curve(p, self._grid())[2])
        if self.decay:
            parts.append(np.sqrt(self.decay) * p[self._decayed(p)])
        return np.concatenate(parts)

    def gradient(self, p: np.ndarray) -> np.ndarray:
        return self.expand(p, "gauss_newton")[1]

    def expand(self, p: np.ndarray, method: str) -> tuple[float, np.ndarray, np.ndarray]:
        """Loss, gradient, and the matrix of second derivatives by the weights.

        gauss_newton leaves out the part with the curvature of the network itself. newton has it;
        it is only written out for the plain loss, which is all the comparison needs.
        """
        r = self._residuals(p)
        rows = [jacobian(p, self.x) / np.sqrt(len(self.x))]
        if self.bend:
            rows.append(np.sqrt(self.bend / BEND_POINTS) * jacobian_bend(p, self._grid()))
        if self.decay:
            rows.append(np.sqrt(self.decay) * np.eye(len(p))[self._decayed(p)])
        j = np.vstack(rows)
        matrix = 2 * j.T @ j
        if method == "newton":
            if self.bend or self.decay:
                raise ValueError("newton is only written for the plain loss")
            matrix += self._own_curvature(p, 2 * r / np.sqrt(len(self.x)))
        return float(r @ r), 2 * j.T @ r, matrix

    def _own_curvature(self, p: np.ndarray, r: np.ndarray) -> np.ndarray:
        """Sum over the points of r times the second derivatives of f by the weights."""
        _, _, v, _ = _parts(p)
        _, s, k = _units(p, self.x)
        x, h = self.x, len(v)
        out = np.zeros((len(p), len(p)))
        w_, b_, v_ = (np.arange(h) + i * h for i in range(3))
        out[w_, w_], out[b_, b_] = v * ((r * x**2) @ k), v * (r @ k)
        for a, b, value in ((w_, b_, v * ((r * x) @ k)), (w_, v_, (r * x) @ s), (b_, v_, r @ s)):
            out[a, b] = out[b, a] = value
        return out


def descend(o: Objective, p: np.ndarray, method: str, rate: float = LEARNING_RATE) -> Iterator[np.ndarray]:
    """The weights after every step. Ends when no step helps any more; Adam never ends."""
    if method == "adam":
        yield from _adam(o, p, rate)
    elif method in METHODS:
        yield from _damped(o, p, method)
    else:
        raise ValueError(f"unknown method {method!r}")


def _adam(o: Objective, p: np.ndarray, rate: float) -> Iterator[np.ndarray]:
    m, s, t = np.zeros_like(p), np.zeros_like(p), 0
    plain = not (o.bend or o.decay)
    while True:
        t += 1
        if plain:  # backpropagation, without building matrices that Adam does not need
            r = 2 * (curve(p, o.x)[0] - o.y) / len(o.x)
            g = _backward(p, o.x, r)
        else:
            g = o.gradient(p)
        m, s = 0.9 * m + 0.1 * g, 0.999 * s + 0.001 * g**2
        p = p - rate * (m / (1 - 0.9**t)) / (np.sqrt(s / (1 - 0.999**t)) + 1e-8)
        yield p


def _backward(p: np.ndarray, x: np.ndarray, r: np.ndarray) -> np.ndarray:
    _, _, v, _ = _parts(p)
    t, s, _ = _units(p, x)
    back = r[:, None] * s * v
    return np.concatenate([x @ back, back.sum(0), r @ t, [r.sum()]])


def _damped(o: Objective, p: np.ndarray, method: str) -> Iterator[np.ndarray]:
    """Both curvature methods with the same damping, so only the matrix differs."""
    damping = 1e-2
    loss, g, matrix = o.expand(p, method)
    while damping < 1e12:
        try:
            step = cho_solve(cho_factor(matrix + damping * np.eye(len(p))), -g)
        except (LinAlgError, ValueError):  # not a valley in every direction: damp more
            damping *= 4
            continue
        new = p + step
        after = o.loss(new)
        if not after < loss:
            damping *= 4
            continue
        p, damping = new, max(damping / 3, 1e-15)
        yield p
        if loss - after < 1e-14 * loss or after < 1e-28:
            return
        loss, g, matrix = o.expand(p, method)


class _Scale:
    """The network learns numbers around 0 with spread 1."""

    def __init__(self, fit: Split):
        self.x0, self.xs = float(np.mean(fit.x)), float(np.std(fit.x)) or 1.0
        self.y0 = float(np.mean(fit.y))
        self.ys = float(np.std(fit.y)) if np.ptp(fit.y) > 0 else 1.0

    def __call__(self, s: Split) -> Split:
        return Split((s.x - self.x0) / self.xs, (s.y - self.y0) / self.ys)

    def curve(self, networks: list[np.ndarray]) -> Curve:
        def values(at: np.ndarray) -> Values:
            x = (np.asarray(at, dtype=float) - self.x0) / self.xs
            f, d1, d2 = np.mean([curve(p, x) for p in networks], axis=0)
            return f * self.ys + self.y0, d1 * self.ys / self.xs, d2 * self.ys / self.xs**2

        return values


def _error(p: np.ndarray, s: Split) -> float:
    return float(np.mean((curve(p, s.x)[0] - s.y) ** 2))


def fit(
    train: Split, stop: Split, rng: np.random.Generator, bend: float = 0.0, decay: float = 0.0,
    starts: int = 3, steps: int = 150,
) -> Curve:
    """Average of a few networks. Each keeps the weights with the lowest error on `stop`.

    Always Gauss-Newton, so that arms with and without a penalty differ in the penalty only.
    """
    scale = _Scale(train)
    a, b = scale(train), scale(stop)
    o = Objective(a.x, a.y, bend, decay)
    networks = []
    for _ in range(starts):
        best = _initial(rng, (1, HIDDEN, 1))
        lowest = _error(best, b)
        for _, p in zip(range(steps), descend(o, best, "gauss_newton")):
            if (now := _error(p, b)) < lowest:
                best, lowest = p, now
        networks.append(best)
    return scale.curve(networks)


def fit_chosen(
    train: Split, stop: Split, rng: np.random.Generator, penalty: str,
    strengths: tuple[float, ...] = STRENGTHS,
) -> tuple[Curve, float]:
    """The strength with the lowest error on `stop`. Every strength has the same starting weights."""
    state = rng.bit_generator.state
    best = None
    for strength in strengths:
        rng.bit_generator.state = state
        found = fit(train, stop, rng, **{penalty: strength})
        error = float(np.mean((found(stop.x)[0] - stop.y) ** 2))
        if best is None or error < best[0]:
            best = error, found, strength
    return best[1], best[2]


def spline(train: Split, stop: Split) -> Curve:
    """A smoothing spline: the classic penalty on f'', with its strength from cross-validation.

    It needs no points to stop on, so it learns from them: every method sees the same data.
    """
    x, y = np.r_[train.x, stop.x], np.r_[train.y, stop.y]
    order = np.argsort(x)
    s = make_smoothing_spline(x[order], y[order])
    d1, d2 = s.derivative(), s.derivative(2)
    return lambda at: (s(at), d1(at), d2(at))


def race(
    train: Split, stop: Split, rng: np.random.Generator, method: str, seconds: tuple[float, ...],
    rate: float = LEARNING_RATE,
) -> list[tuple[Curve, float, int]]:
    """One network, stopped at each processor time: its curve, its training loss, its steps."""
    scale = _Scale(train)
    a, b = scale(train), scale(stop)
    o = Objective(a.x, a.y)
    best = _initial(rng, (1, HIDDEN, 1))
    lowest, found, taken, last = _error(best, b), [], 0, best
    began = process_time()
    for last in descend(o, best, method, rate):
        spent = process_time() - began
        while len(found) < len(seconds) and spent >= seconds[len(found)]:
            found.append((scale.curve([best]), o.loss(best), taken))
        if len(found) == len(seconds):
            return found
        taken += 1
        if (now := _error(last, b)) < lowest:
            best, lowest = last, now
    while len(found) < len(seconds):  # it ended early, nothing changes any more
        found.append((scale.curve([best]), o.loss(best), taken))
    return found


def true_curve(e: Node, x: np.ndarray) -> Values:
    s = sp.Symbol("x", real=True)
    f = _to_sympy(e, s)
    with np.errstate(all="ignore"):
        return tuple(np.broadcast_to(sp.lambdify(s, sp.diff(f, s, n), "numpy")(x), x.shape).astype(float)
                     for n in range(3))
