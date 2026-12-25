"""Evaluation budget and fitness. Fitness is the only judge of a candidate."""

import math
from dataclasses import dataclass

import numpy as np

from physlaw.expr import Node, evaluate
from physlaw.tasks import Split

ERROR_FLOOR = 1e-8


class BudgetExhausted(Exception):
    """Raised instead of running a prediction the budget does not cover."""


class Counter:
    """Counts predictions: one expression on one split is one evaluation."""

    def __init__(self, limit: int):
        if limit < 1:
            raise ValueError("limit must be at least 1")
        self.limit = limit
        self.spent = 0

    @property
    def fraction(self) -> float:
        return self.spent / self.limit

    def predict(self, e: Node, x: np.ndarray) -> np.ndarray:
        if self.spent >= self.limit:
            raise BudgetExhausted
        self.spent += 1
        return evaluate(e, x)


@dataclass(frozen=True)
class FitnessConfig:
    w_accuracy: float = 0.6
    w_generalization: float = 0.4
    w_physics: float = 0.1  # only used when the task has soft constraints
    lambda0: float = 0.6
    decay: float = 3.0
    lambda_fixed: float = 0.05
    max_size: int = 30


def nmse(pred: np.ndarray, y: np.ndarray, scale: float) -> float:
    if not np.isfinite(pred).all():
        return math.inf
    with np.errstate(over="ignore"):
        return float(np.mean((pred - y) ** 2) / scale)


def y_scale(train: Split) -> float:
    # np.var of equal values can be a tiny non-zero number, so test the range.
    return float(np.var(train.y)) if np.ptp(train.y) > 0 else 1.0


def accuracy(err: float) -> float:
    """Log scale: 0 at the error of predicting the mean, 1 at ERROR_FLOOR."""
    score = math.log10(max(err, ERROR_FLOOR)) / math.log10(ERROR_FLOOR)
    return min(max(score, 0.0), 1.0)


def base_score(
    acc: float, gen: float, cfg: FitnessConfig, physics: float | None = None
) -> float:
    fit = cfg.w_accuracy * acc + cfg.w_generalization * gen
    if physics is None:
        return fit
    return (1 - cfg.w_physics) * fit + cfg.w_physics * physics


def lambda_at(t: float, cfg: FitnessConfig) -> float:
    return cfg.lambda0 * math.exp(-cfg.decay * t)


def penalized(base: float, size: int, lam: float, cfg: FitnessConfig) -> float:
    return min(max(base - lam * size / cfg.max_size, 0.0), 1.0)
