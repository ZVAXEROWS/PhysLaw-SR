"""Constant fitting where every prediction is charged to the counter."""

import math

import numpy as np
from scipy.optimize import least_squares

from physlaw.expr import Node, get_constants, set_constants
from physlaw.fitness import Counter, nmse, y_scale
from physlaw.tasks import Split

RESIDUAL_LIMIT = 1e6


class _FitLimit(Exception):
    pass


def fit_constants(
    e: Node, train: Split, counter: Counter, max_evals: int = 40
) -> tuple[Node, float]:
    """Best expression seen and its train NMSE. Raises BudgetExhausted if the budget ends."""
    scale = y_scale(train)
    start = get_constants(e)
    first = counter.predict(e, train.x)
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
            pred = counter.predict(set_constants(e, c), train.x)
            used += 1
        err = nmse(pred, train.y, scale)
        if err < best_err:
            best_err, best = err, c.copy()
        res = (pred - train.y) / math.sqrt(scale)
        res = np.nan_to_num(
            res, nan=RESIDUAL_LIMIT, posinf=RESIDUAL_LIMIT, neginf=-RESIDUAL_LIMIT
        )
        return np.clip(res, -RESIDUAL_LIMIT, RESIDUAL_LIMIT)

    try:
        least_squares(residuals, start, method="trf")
    except _FitLimit:
        pass
    return set_constants(e, best), best_err
