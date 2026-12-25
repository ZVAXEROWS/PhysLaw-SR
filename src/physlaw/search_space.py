"""Operator weights from the fingerprint. Unlikely operators get rarer, never removed."""

import math
from dataclasses import dataclass

from physlaw.expr import ARITY
from physlaw.fingerprint import Fingerprint

LIKELY, UNLIKELY = 10, 1

# Chosen on the development laws, see docs/phase-2-plan.md.
STRAIGHT = 0.06
CLEARLY_BETTER = 0.6
LOG_SLOPE_MARGIN = 0.15
QUADRATIC_SPREAD = 0.35


@dataclass(frozen=True)
class SearchSpace:
    verdict: str
    weights: dict[str, int]
    reasons: dict[str, str]

    @property
    def operators(self) -> tuple[str, ...]:
        """Each operator repeated by its weight, so a uniform draw follows the weights.

        Equal weights reduce to one of each, which searches exactly like phase 1.
        """
        unit = math.gcd(*self.weights.values())
        return tuple(op for op, w in self.weights.items() for _ in range(w // unit))


def choose_operators(f: Fingerprint) -> SearchSpace:
    verdict, unlikely, evidence = _judge(f)
    return SearchSpace(
        verdict=verdict,
        weights={op: UNLIKELY if op in unlikely else LIKELY for op in ARITY},
        reasons={
            op: f"{'unlikely' if op in unlikely else 'likely'}: {verdict} ({evidence})"
            for op in ARITY
        },
    )


def _judge(f: Fingerprint) -> tuple[str, set[str], str]:
    if not f.usable:
        return "unclear", set(), "too little data to measure"
    fits = f"misfit in x {_text(f.misfit_x)}, in ln x {_text(f.misfit_log_x)}"
    if _straight(f.misfit_x, f.misfit_log_x):
        return "exponential-like", {"log"}, fits
    if _straight(f.misfit_log_x, f.misfit_x):
        evidence = f"{fits}, slope {_text(f.slope_log_x)}"
        if abs(f.slope_log_x + 1) < LOG_SLOPE_MARGIN:
            return "logarithm-like", {"exp"}, evidence
        return "power-like", {"exp", "log"}, evidence
    evidence = f"{fits}, curvature spread {f.curvature_spread:.3g}"
    if f.curvature_spread < QUADRATIC_SPREAD:
        return "quadratic-like", {"exp", "log"}, evidence
    return "unclear", set(), evidence


def _straight(misfit: float | None, other: float | None) -> bool:
    if misfit is None or other is None:
        return False
    return misfit < STRAIGHT and misfit < CLEARLY_BETTER * other


def _text(value: float | None) -> str:
    return "none" if value is None else f"{value:.3g}"
