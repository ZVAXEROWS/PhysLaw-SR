"""What an advisor may see, and a fixed rule that advises from it.

Reads the train split only. Holds no fitness, error size, formula or data value.
"""

from collections.abc import Iterable
from dataclasses import dataclass

import numpy as np

from physlaw.expr import evaluate
from physlaw.fingerprint import measure
from physlaw.population import Population
from physlaw.tasks import Split

AVERAGES = 12
DIGITS = 3
MIN_RANGE = 0.1  # the rule stays silent when the families differ by less


@dataclass(frozen=True)
class Residuals:
    """Shape of what a family's best formula misses. None: it has no formula yet."""

    family: str
    averages: tuple[float, ...] | None  # from low to high x, in units of the spread
    neighbor_correlation: float | None
    sign_changes: int | None


@dataclass(frozen=True)
class Evidence:
    residuals: tuple[Residuals, ...]
    shape: dict[str, float | None] | None  # None: the shape of the data is unclear


def gather(train: Split, populations: Iterable[Population]) -> Evidence:
    order = np.argsort(train.x, kind="stable")
    x, y = train.x[order], train.y[order]
    return Evidence(tuple(_residuals(p, x, y) for p in populations), _shape(train))


def rule_advice(e: Evidence) -> np.ndarray:
    """High advice where neighboring residuals are unrelated: little structure is missing."""
    found = [r.neighbor_correlation for r in e.residuals]
    known = [r for r in found if r is not None]
    if not known:
        return np.zeros(len(found))
    r = np.clip([max(known) if v is None else v for v in found], 0, 1)
    if np.ptp(r) < MIN_RANGE - 1e-9:
        return np.zeros(len(r))
    return 1 - 2 * (r - r.min()) / np.ptp(r)


def _residuals(p: Population, x: np.ndarray, y: np.ndarray) -> Residuals:
    if p.best is None:
        return Residuals(p.family, None, None, None)
    r = y - evaluate(p.best.expr, x)
    if not np.isfinite(r).all():
        return Residuals(p.family, None, None, None)
    largest = np.abs(r).max()
    if largest > 0:
        r = r / largest  # first, so that the squares cannot overflow
        r = r / np.sqrt(np.mean(r**2))
    power = float(np.sum(r**2))
    signs = np.sign(r[r != 0])
    return Residuals(
        family=p.family,
        averages=tuple(_rounded(part.mean()) for part in np.array_split(r, AVERAGES)),
        # Around zero, not around the mean: a constant offset is structure too.
        neighbor_correlation=_rounded(np.sum(r[1:] * r[:-1]) / power) if power else 0.0,
        sign_changes=int(np.sum(signs[1:] != signs[:-1])),
    )


def _shape(train: Split) -> dict[str, float | None] | None:
    f = measure(train)
    if not f.usable:
        return None
    names = ("direction", "misfit_x", "misfit_log_x", "slope_log_x", "curvature_spread")
    values = {name: getattr(f, name) for name in names}
    return {n: _rounded(v) if v is not None and np.isfinite(v) else None for n, v in values.items()}


def _rounded(v: float) -> float:
    return round(float(v), DIGITS) + 0.0  # + 0.0 turns -0.0 into 0.0
