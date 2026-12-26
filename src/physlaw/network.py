"""A small neural network that learns y = f(x). NumPy and SciPy only."""

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize

from physlaw.tasks import Split


@dataclass(frozen=True)
class NetworkConfig:
    hidden: tuple[int, ...] = (16,)  # units of each tanh layer
    starts: int = 5  # networks from different random weights, averaged
    max_steps: int = 3000

    def __post_init__(self):
        if not self.hidden or min(*self.hidden, self.starts, self.max_steps) < 1:
            raise ValueError("the network needs at least one layer, unit, start and step")


def train(
    fit: Split, stop: Split, rng: np.random.Generator, config: NetworkConfig = NetworkConfig()
) -> Callable[[np.ndarray], np.ndarray]:
    """Learns `fit`. Each network keeps its weights from the step with the lowest error on `stop`.

    L-BFGS and not Adam: with Adam the error on clean data stayed so large that the exact law
    could not get a good score (docs/network-experiment-plan.md).
    """
    x_shift, x_scale = float(np.mean(fit.x)), float(np.std(fit.x)) or 1.0
    y_shift, y_scale = float(np.mean(fit.y)), float(np.std(fit.y)) if np.ptp(fit.y) > 0 else 1.0
    layers = (1, *config.hidden, 1)
    x, y = (fit.x - x_shift) / x_scale, (fit.y - y_shift) / y_scale
    x_stop, y_stop = (stop.x - x_shift) / x_scale, (stop.y - y_shift) / y_scale

    def one() -> np.ndarray:
        best = _initial(rng, layers)
        lowest = np.inf

        def watch(p: np.ndarray) -> None:
            nonlocal best, lowest
            err = np.mean((_forward(p, layers, x_stop)[-1][:, 0] - y_stop) ** 2)
            if err < lowest:
                best, lowest = p.copy(), err

        minimize(
            loss_and_gradient, best, args=(layers, x, y), jac=True, method="L-BFGS-B",
            callback=watch,
            options={"maxiter": config.max_steps, "maxfun": 2 * config.max_steps,
                     "ftol": 1e-15, "gtol": 1e-10},
        )
        return best

    networks = [one() for _ in range(config.starts)]

    def predict(at: np.ndarray) -> np.ndarray:
        scaled = (np.asarray(at, dtype=float) - x_shift) / x_scale
        out = [_forward(p, layers, scaled)[-1][:, 0] for p in networks]
        return np.mean(out, axis=0) * y_scale + y_shift

    return predict


def loss_and_gradient(
    params: np.ndarray, layers: tuple[int, ...], x: np.ndarray, y: np.ndarray
) -> tuple[float, np.ndarray]:
    """Mean squared error and its gradient by backpropagation."""
    values = _forward(params, layers, x)
    diff = values[-1][:, 0] - y
    delta = (2 * diff / len(x))[:, None]  # derivative by the input of the layer above
    parts = []
    weights = _weights(params, layers)
    for i in reversed(range(len(weights))):
        parts.append(np.concatenate([(values[i].T @ delta).ravel(), delta.sum(0)]))
        if i:
            delta = delta @ weights[i][0].T * (1 - values[i] ** 2)
    return float(np.mean(diff**2)), np.concatenate(parts[::-1])


def _weights(params: np.ndarray, layers: tuple[int, ...]) -> list[tuple[np.ndarray, np.ndarray]]:
    """Weights and biases per layer, stored one after another."""
    found, at = [], 0
    for a, b in zip(layers, layers[1:]):
        found.append((params[at : at + a * b].reshape(a, b), params[at + a * b : at + (a + 1) * b]))
        at += (a + 1) * b
    return found


def _forward(params: np.ndarray, layers: tuple[int, ...], x: np.ndarray) -> list[np.ndarray]:
    """The input, the output of every hidden layer, and the prediction."""
    values = [np.reshape(x, (-1, 1))]
    weights = _weights(params, layers)
    for i, (w, b) in enumerate(weights):
        out = values[-1] @ w + b
        values.append(np.tanh(out) if i < len(weights) - 1 else out)
    return values


def _initial(rng: np.random.Generator, layers: tuple[int, ...]) -> np.ndarray:
    parts = []
    for i, (a, b) in enumerate(zip(layers, layers[1:])):
        last = i == len(layers) - 2
        parts.append(rng.normal(scale=1 / np.sqrt(a), size=a * b))
        parts.append(np.zeros(b) if last else rng.normal(size=b))
    return np.concatenate(parts)
