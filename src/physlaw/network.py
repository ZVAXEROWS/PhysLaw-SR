"""One input, one tanh layer, one output, trained with Adam."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

HIDDEN = 16
MAX_STEPS = 6000
CHECK_EVERY = 100
LEARNING_RATE = 0.01
HELD_OUT = 0.2


@dataclass(frozen=True)
class Network:
    """params holds input weights, input biases, output weights, then the output bias."""

    params: np.ndarray
    x_shift: float = 0.0
    x_scale: float = 1.0
    y_shift: float = 0.0
    y_scale: float = 1.0

    @staticmethod
    def random(rng: np.random.Generator, hidden: int = HIDDEN) -> Network:
        return Network(_initial(rng, hidden))

    def predict(self, x: np.ndarray) -> np.ndarray:
        out, _ = _forward(self.params, (np.asarray(x) - self.x_shift) / self.x_scale)
        return out * self.y_scale + self.y_shift


def _initial(rng: np.random.Generator, hidden: int) -> np.ndarray:
    inner = rng.normal(size=2 * hidden)
    outer = rng.normal(scale=1 / np.sqrt(hidden), size=hidden)
    return np.concatenate([inner, outer, [0.0]])


def _split(params: np.ndarray):
    h = (len(params) - 1) // 3
    return params[:h], params[h : 2 * h], params[2 * h : 3 * h], params[-1]


def _forward(params: np.ndarray, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    w, b, v, c = _split(params)
    hidden = np.tanh(np.multiply.outer(x, w) + b)
    return hidden @ v + c, hidden


def loss_and_gradient(
    params: np.ndarray, x: np.ndarray, y: np.ndarray
) -> tuple[float, np.ndarray]:
    """Mean squared error and its gradient by backpropagation."""
    _, _, v, _ = _split(params)
    out, hidden = _forward(params, x)
    d_out = 2 * (out - y) / len(x)
    d_hidden = np.multiply.outer(d_out, v) * (1 - hidden**2)
    grad = np.concatenate([x @ d_hidden, d_hidden.sum(0), d_out @ hidden, [d_out.sum()]])
    return float(np.mean((out - y) ** 2)), grad


def _adam(params, x, y, steps, watch=None):
    """Final parameters, and the watched loss after every CHECK_EVERY steps."""
    params, m, s = params.copy(), np.zeros_like(params), np.zeros_like(params)
    watched = []
    for t in range(1, steps + 1):
        _, g = loss_and_gradient(params, x, y)
        m = 0.9 * m + 0.1 * g
        s = 0.999 * s + 0.001 * g**2
        params -= LEARNING_RATE * (m / (1 - 0.9**t)) / (np.sqrt(s / (1 - 0.999**t)) + 1e-8)
        if watch is not None and t % CHECK_EVERY == 0:
            watched.append(np.mean((_forward(params, watch[0])[0] - watch[1]) ** 2))
    return params, watched


def train_network(
    x: np.ndarray, y: np.ndarray, rng: np.random.Generator, hidden: int = HIDDEN
) -> Network:
    """Picks the number of steps on held-out points, then retrains on all of them."""
    x_shift, x_scale = float(np.mean(x)), float(np.std(x)) or 1.0
    y_shift, y_scale = float(np.mean(y)), float(np.std(y)) if np.ptp(y) > 0 else 1.0
    xs, ys = (x - x_shift) / x_scale, (y - y_shift) / y_scale
    start = _initial(rng, hidden)
    order = rng.permutation(len(x))
    out, kept = np.split(order, [int(HELD_OUT * len(x))])
    _, watched = _adam(start, xs[kept], ys[kept], MAX_STEPS, (xs[out], ys[out]))
    steps = CHECK_EVERY * (1 + int(np.argmin(watched)))
    params, _ = _adam(start, xs, ys, steps)
    return Network(params, x_shift, x_scale, y_shift, y_scale)
