"""Splits a budget between populations: w = ε/k + (1 − ε)·softmax(s/τ + β·a)."""

from collections.abc import Sequence

import numpy as np

MIN_STD = 0.01  # fitness gaps smaller than this are not inflated


def z_scores(fitness: Sequence[float | None]) -> np.ndarray:
    """None means no valid formula yet, and takes the lowest of the others."""
    known = [f for f in fitness if f is not None]
    if not known:
        return np.zeros(len(fitness))
    f = np.array([min(known) if v is None else v for v in fitness])
    return (f - f.mean()) / max(f.std(), MIN_STD)


def weights(
    scores: np.ndarray,
    epsilon: float,
    tau: float,
    beta: float = 0.0,
    advice: np.ndarray | None = None,
) -> np.ndarray:
    logits = scores / tau
    if advice is not None:
        logits = logits + beta * advice
    e = np.exp(logits - logits.max())
    return epsilon / len(scores) + (1 - epsilon) * e / e.sum()


def favor(index: int, k: int, epsilon: float) -> np.ndarray:
    """The strongest allocation the rule allows: one population gets all but the floor."""
    w = np.full(k, epsilon / k)
    w[index] += 1 - epsilon
    return w


def split(total: int, w: np.ndarray) -> list[int]:
    """Whole evaluations that sum to total. Largest remainders are rounded up."""
    exact = total * w
    parts = np.floor(exact).astype(int)
    for i in np.argsort(parts - exact, kind="stable")[: total - parts.sum()]:
        parts[i] += 1
    return parts.tolist()
