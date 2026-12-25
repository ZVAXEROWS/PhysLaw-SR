"""Shape of the data, measured before any search. Reads the train split only."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.interpolate import make_smoothing_spline

from physlaw.tasks import Split

MIN_POINTS = 8
GRID_POINTS = 50
FFT_POINTS = 64
SAME_X = 1e-9  # points closer than this share of the range are one point
EDGE = 0.08  # spline derivatives are poor at the ends


@dataclass(frozen=True)
class Fingerprint:
    usable: bool
    direction: int = 0  # 1 rising, -1 falling, 0 when f' changes sign
    inflects: float = 0.0  # share of the grid where f'' has the minority sign
    curvature_spread: float = 0.0  # std(f'') / |mean(f'')|, near 0 for a quadratic
    misfit_x: float | None = None  # ln|f'| against x, near 0 for an exponential
    misfit_log_x: float | None = None  # ln|f'| against ln x, near 0 for power and log
    slope_log_x: float | None = None  # -1 for a logarithm, p - 1 for x**p
    periodicity: float = 0.0  # share of FFT power in the strongest frequency


def measure(train: Split) -> Fingerprint:
    width = np.ptp(train.x)
    if width == 0 or np.ptp(train.y) == 0:
        return Fingerprint(usable=False)
    # Dividing by the range makes the result independent of the units of x.
    x, y = _distinct(train.x / width, train.y)
    if len(x) < MIN_POINTS:
        return Fingerprint(usable=False)
    try:
        spline = make_smoothing_spline(x, y)
    except ValueError:  # x too unevenly spaced for a stable fit
        return Fingerprint(usable=False)
    grid = np.linspace(*np.quantile(x, [EDGE, 1 - EDGE]), GRID_POINTS)
    slope, curve = spline.derivative()(grid), spline.derivative(2)(grid)

    direction = 1 if (slope > 0).all() else -1 if (slope < 0).all() else 0
    misfit_x = misfit_log_x = slope_log_x = None
    if direction:
        # ln|f'| rather than ln|y|: a constant offset in y then makes no difference.
        log_slope = np.log(np.abs(slope))
        misfit_x, _ = _line(grid, log_slope)
        if grid[0] > 0:
            misfit_log_x, slope_log_x = _line(np.log(grid), log_slope)
    mean_curve = abs(float(np.mean(curve)))
    bent_up = float(np.mean(curve > 0))
    return Fingerprint(
        usable=True,
        direction=direction,
        inflects=min(bent_up, 1 - bent_up),
        curvature_spread=float(np.std(curve)) / mean_curve if mean_curve else float("inf"),
        misfit_x=misfit_x,
        misfit_log_x=misfit_log_x,
        slope_log_x=slope_log_x,
        periodicity=_periodicity(x, y),
    )


def _distinct(x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Sorted x (range 1) without repeats; y is averaged where x repeats."""
    order = np.argsort(x, kind="stable")
    x, y = x[order], y[order]
    first = np.r_[True, np.diff(x) > SAME_X]
    group = np.cumsum(first) - 1
    return x[first], np.bincount(group, weights=y) / np.bincount(group)


def _line(u: np.ndarray, v: np.ndarray) -> tuple[float, float]:
    """RMS error and slope of the best straight line."""
    slope, offset = np.polyfit(u, v, 1)
    return float(np.std(v - slope * u - offset)), float(slope)


def _periodicity(x: np.ndarray, y: np.ndarray) -> float:
    even = np.linspace(x[0], x[-1], FFT_POINTS)
    v = np.interp(even, x, y)
    v = v - np.polyval(np.polyfit(even, v, 2), even)
    power = np.abs(np.fft.rfft(v))[1:] ** 2
    total = float(power.sum())
    return float(power.max()) / total if total else 0.0
