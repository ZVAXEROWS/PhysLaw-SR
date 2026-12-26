"""How close an equation is to the true function, on 1,000 fixed points."""

import numpy as np

from physlaw.expr import Node, evaluate
from physlaw.tasks import X_EXTRAPOLATE, X_HIGH, X_LOW

POINTS = 1000
NEAR_ZERO = 0.01  # share of the output range; closer to zero there is no relative error


def points() -> np.ndarray:
    """Centers of 1,000 equal steps over the whole domain. No split uses them."""
    return X_LOW + (np.arange(POINTS) + 0.5) * (X_EXTRAPOLATE - X_LOW) / POINTS


def measure(found: Node | None, truth: Node) -> dict[str, dict[str, float | int | None]]:
    """Errors over the whole domain, inside the range of the data, and beyond it.

    The scale of the accuracy is always the output range over the whole domain. An equation
    without a finite value at some point has no errors there, and accuracy 0.
    """
    x = points()
    y = evaluate(truth, x)
    predicted = np.full(POINTS, np.nan) if found is None else evaluate(found, x)
    scale = float(np.ptp(y))
    inside = x <= X_HIGH
    parts = {"whole": np.full(POINTS, True), "inside": inside, "beyond": ~inside}
    return {name: _part(predicted[at], y[at], scale) for name, at in parts.items()}


def _part(predicted: np.ndarray, y: np.ndarray, scale: float) -> dict[str, float | int | None]:
    with np.errstate(all="ignore"):
        error = np.abs(predicted - y)
        rmse = float(np.sqrt(np.mean(error**2)))
    invalid = int(np.sum(~np.isfinite(error)))
    far = np.abs(y) > NEAR_ZERO * scale
    shared = {"points": len(y), "invalid_points": invalid, "relative_points": int(far.sum())}
    if invalid or not np.isfinite(rmse):
        return {"mae": None, "rmse": None, "max_error": None, "relative_error": None,
                "accuracy": 0.0, **shared}
    mae = float(error.mean())
    return {
        "mae": mae,
        "rmse": rmse,
        "max_error": float(error.max()),
        "relative_error": float(np.mean(error[far] / np.abs(y[far]))) if far.any() else None,
        "accuracy": 100 * max(0.0, 1 - mae / scale),
        **shared,
    }
