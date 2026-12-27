"""Constant fitting where every prediction is charged to the counter."""

import math

import numpy as np
from scipy.optimize import least_squares

from physlaw.expr import Node, get_constants, set_constants
from physlaw.fitness import Counter, nmse, target_values, y_scale
from physlaw.tasks import Split

RESIDUAL_LIMIT = 1e6
# Looser than SciPy's 1e-8 so hopeless fits stop early. Measured on the logistic
# from random starts: 1e-8 solves 93%, 1e-4 84%, 1e-2 68%, at 103, 90 and 68 evaluations.
COST_TOLERANCE = 1e-4


class _FitLimit(Exception):
    pass


def fit_constants(
    e: Node, train: Split, counter: Counter, max_evals: int = 200
) -> tuple[Node, float]:
    """Best expression seen and its train NMSE. Raises BudgetExhausted if the budget ends."""
    scale = y_scale(train)
    start = get_constants(e)
    first = target_values(e, train, counter)
    best_err, best = nmse(first, train.y, scale), start
    if len(start) == 0 or not math.isfinite(best_err):
        return e, best_err

    used = 1
    cached = first  # least_squares asks for the starting point again; do not pay twice

    def residuals(c: np.ndarray) -> np.ndarray:
        nonlocal used, cached, best_err, best
        if cached is not None:
            pred, cached = cached, None
        else:
            if used >= max_evals:
                raise _FitLimit
            pred = target_values(set_constants(e, c), train, counter)
            used += 1
        err = nmse(pred, train.y, scale)
        if err < best_err:
            best_err, best = err, c.copy()
        with np.errstate(all="ignore"):
            res = (pred - train.y) / math.sqrt(scale)
        res = np.nan_to_num(
            res, nan=RESIDUAL_LIMIT, posinf=RESIDUAL_LIMIT, neginf=-RESIDUAL_LIMIT
        )
        return np.clip(res, -RESIDUAL_LIMIT, RESIDUAL_LIMIT)

    try:
        least_squares(residuals, start, method="trf", ftol=COST_TOLERANCE)
    except _FitLimit:
        pass
    return set_constants(e, best), best_err
