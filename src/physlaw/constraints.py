"""Known domain laws, checked on a grid. They come from the task, never from the data."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

GRID_POINTS = 50
STEP_TOLERANCE = 1e-9  # relative to the range of the values


def _positive(v: np.ndarray) -> np.ndarray:
    return v > 0


def _increasing(v: np.ndarray) -> np.ndarray:
    return np.diff(v) >= -STEP_TOLERANCE * np.ptp(v)


def _decreasing(v: np.ndarray) -> np.ndarray:
    return _increasing(-v)


_RULES = {"positive": _positive, "increasing": _increasing, "decreasing": _decreasing}


@dataclass(frozen=True)
class Constraints:
    """Hard rules reject a formula. Soft rules only feed the PhysicsScore."""

    hard: tuple[str, ...] = ()
    soft: tuple[str, ...] = ()
    low: float = 0.5
    high: float = 7.5

    def __post_init__(self):
        unknown = {*self.hard, *self.soft} - set(_RULES)
        if unknown:
            raise ValueError(f"unknown rule(s): {', '.join(sorted(unknown))}")

    @property
    def grid(self) -> np.ndarray:
        return np.linspace(self.low, self.high, GRID_POINTS)

    def allows(self, values: np.ndarray) -> bool:
        if not np.isfinite(values).all():
            return False
        return all(_RULES[r](values).all() for r in self.hard)

    def physics_score(self, values: np.ndarray) -> float | None:
        if not self.soft:
            return None
        return float(np.mean([_RULES[r](values).mean() for r in self.soft]))
