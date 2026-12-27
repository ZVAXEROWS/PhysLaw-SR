"""Development laws and the data splits drawn from them."""

from dataclasses import dataclass
from functools import reduce

import numpy as np

from physlaw.constraints import Constraints
from physlaw.expr import Node, X, const, evaluate, node

N_TRAIN, N_HOLDOUT, N_VALIDATION, N_TEST_PART = 60, 20, 20, 40
X_LOW, X_HIGH, X_EXTRAPOLATE = 0.5, 5.0, 7.5


@dataclass(frozen=True)
class Law:
    name: str
    expr: Node
    constraints: Constraints = Constraints()


@dataclass(frozen=True)
class Split:
    x: np.ndarray
    y: np.ndarray


@dataclass(frozen=True)
class Data:
    train: Split
    holdout: Split
    validation: Split
    test: Split


def _scaled_exp(rate: float) -> Node:
    return node("exp", node("mul", const(rate), X))


_POLYNOMIAL = node(
    "add",
    node("sub", node("mul", const(0.5), node("pow", X, const(2.0))), node("mul", const(2.0), X)),
    const(1.0),
)

_FALLING = Constraints(hard=("positive", "decreasing"))
_RISING = Constraints(hard=("positive", "increasing"))

DEV_LAWS: dict[str, Law] = {
    law.name: law
    for law in (
        Law("exponential", node("mul", const(2.5), _scaled_exp(-0.6)), _FALLING),
        Law("power", node("mul", const(3.0), node("pow", X, const(1.7))), _RISING),
        Law(
            "logarithmic",
            node("add", const(1.2), node("mul", const(2.3), node("log", X))),
            Constraints(hard=("increasing",)),
        ),
        Law("polynomial", _POLYNOMIAL),
        Law(
            "logistic",
            node("div", const(4.0), node("add", const(1.0), node("mul", const(20.0), _scaled_exp(-1.5)))),
            _RISING,
        ),
    )
}

# Laws that random filling rarely solves, chosen in docs/phase-2-hard-laws-test.md.
# They are development tasks: do not reuse them as unseen test laws.
_POSITIVE = Constraints(hard=("positive",))
_SQUARE = node("pow", X, const(2.0))

HARD_LAWS: dict[str, Law] = {
    law.name: law
    for law in (
        Law(
            "power_log",
            node("add", node("mul", const(0.5), _SQUARE), node("mul", const(3.0), node("log", X))),
            Constraints(hard=("increasing",)),
        ),
        Law(
            "hill",
            node("div", node("mul", const(5.0), _SQUARE), node("add", const(4.0), _SQUARE)),
            _RISING,
        ),
        Law(
            "gaussian",
            node(
                "mul",
                const(3.0),
                node(
                    "exp",
                    node("mul", const(-0.5), node("pow", node("sub", X, const(2.5)), const(2.0))),
                ),
            ),
            _POSITIVE,
        ),
        Law(
            "two_exponentials",
            node(
                "sub",
                node("mul", const(3.0), _scaled_exp(-0.4)),
                node("mul", const(3.0), _scaled_exp(-2.0)),
            ),
            _POSITIVE,
        ),
        DEV_LAWS["logistic"],
        Law(
            "exponential_linear",
            node(
                "add",
                node("mul", const(4.0), _scaled_exp(-1.0)),
                node("mul", const(0.5), X),
            ),
            _POSITIVE,
        ),
    )
}


def _sum(*terms: Node) -> Node:
    return reduce(lambda a, b: node("add", a, b), terms)


def _times(*factors: Node | float) -> Node:
    nodes = (f if isinstance(f, Node) else const(f) for f in factors)
    return reduce(lambda a, b: node("mul", a, b), nodes)


def _minus(a: Node, b: Node) -> Node:
    return node("sub", a, b)


def _over(a: Node, b: Node) -> Node:
    return node("div", a, b)


def _power(p: float) -> Node:
    return node("pow", X, const(p))


def _logistic(top: Node, low: float, scale: float, rate: float) -> Node:
    return _over(top, _sum(const(low), _times(scale, _scaled_exp(rate))))


_XX = _times(X, X)  # squares are written x·x, so they never count as the power family
_LOG = node("log", X)
_FROM_MIDDLE = _minus(X, const(2.5))

# Candidates for the balanced set, in the order approved in docs/phase-4-plan.md.
# Each shows the core shape of its own family and of no other, except x·x.
CANDIDATES: dict[str, tuple[Law, ...]] = {
    "exponential": (
        Law("exp_two_rates", _minus(_times(3.0, _scaled_exp(-0.4)), _times(3.0, _scaled_exp(-2.0)))),
        Law("exp_line", _sum(_times(4.0, _scaled_exp(-1.0)), _times(0.5, X))),
        Law("exp_bell", _times(3.0, node("exp", _times(-0.5, _times(_FROM_MIDDLE, _FROM_MIDDLE))))),
        Law("exp_growth_line", _minus(_times(2.0, _scaled_exp(0.3)), _times(3.0, X))),
        Law("exp_times_x", _times(4.0, X, _scaled_exp(-0.7))),
        Law("exp_square", _sum(_times(5.0, _scaled_exp(-0.8)), _times(0.1, _XX))),
        Law("exp_saturating", _minus(const(4.0), _times(3.0, node("exp", _times(-0.5, _XX))))),
    ),
    "power": (
        Law("pow_root_line", _minus(_times(4.0, _power(0.5)), _times(0.8, X))),
        Law("pow_inverse_line", _sum(_times(3.0, _power(-0.6)), _times(0.5, X))),
        Law("pow_hill", _over(_times(6.0, _power(1.3)), _sum(const(3.0), _power(1.3)))),
        Law("pow_decay", _over(const(5.0), _sum(const(1.0), _power(1.5)))),
        Law("pow_two", _minus(_power(2.4), _times(3.0, _power(1.5)))),
        Law("pow_offset", _minus(const(5.0), _times(3.0, _power(-0.7)))),
        Law("pow_x_over", _over(_times(4.0, X), _sum(const(2.0), _power(1.6)))),
        Law("pow_times_line", _times(0.5, _power(1.5), _minus(const(5.0), X))),
        Law("pow_up_and_down", _sum(_times(2.0, _power(0.6)), _times(3.0, _power(-1.4)))),
        Law("pow_minus_line", _minus(_times(0.4, _power(2.3)), X)),
    ),
    "logarithmic": (
        Law("log_square", _sum(_times(0.5, _XX), _times(3.0, _LOG))),
        Law("log_line", _minus(_times(4.0, _LOG), X)),
        Law("log_squared_line", _sum(_times(2.0, _times(_LOG, _LOG)), X)),
        Law("log_ratio", _over(_times(5.0, _LOG), _sum(const(1.0), X))),
        Law("log_of_square", _times(3.0, node("log", _sum(const(1.0), _XX)))),
        Law("log_times_line", _times(_minus(X, const(3.0)), _LOG)),
        Law("log_over_square", _over(_times(4.0, _LOG), _sum(const(2.0), _XX))),
        Law("log_over_x_line", _sum(_over(_times(2.0, _LOG), X), X)),
        Law("log_x_log_x", _sum(_minus(_times(X, _LOG), _times(2.0, X)), const(3.0))),
    ),
    "polynomial": (
        Law(
            "poly_cubic",
            _sum(_minus(_times(0.2, _times(_XX, X)), _times(1.5, _XX)), _times(3.0, X)),
        ),
        Law(
            "poly_factored_offset",
            _sum(_times(0.3, _times(_XX, _minus(X, const(5.0)))), const(2.0)),
        ),
        Law("poly_quartic", _sum(_minus(_times(0.05, _times(_XX, _XX)), _XX), const(3.0))),
        Law(
            "poly_three_roots",
            _times(0.3, *(_minus(X, const(root)) for root in (1.0, 3.0, 5.0))),
        ),
        Law("poly_two_factors", _times(0.2, _minus(_XX, const(4.0)), _minus(X, const(3.0)))),
        Law("poly_cubic_line", _sum(_minus(_times(0.1, _times(_XX, X)), X), const(2.0))),
        Law(
            "poly_quartic_cubic",
            _sum(_minus(_times(0.05, _times(_XX, _XX)), _times(0.3, _times(_XX, X))), const(2.0)),
        ),
        Law("poly_factored_line", _sum(_times(0.2, _times(_XX, _minus(const(4.0), X))), X)),
        Law(
            "poly_quintic",
            _sum(
                _minus(_times(0.02, _times(_times(_XX, _XX), X)), _times(0.4, _times(_XX, X))),
                _times(3.0, X),
            ),
        ),
    ),
    "logistic": (
        Law("logistic_line", _sum(_logistic(const(3.0), 1.0, 15.0, -2.0), _times(0.4, X))),
        Law("logistic_square", _minus(_logistic(const(5.0), 1.0, 30.0, -1.2), _times(0.1, _XX))),
        Law("logistic_times_x", _logistic(_times(2.0, X), 1.0, 10.0, -1.0)),
        Law("logistic_falling", _sum(const(1.0), _logistic(const(4.0), 1.0, 0.02, 1.5))),
        Law("logistic_offset", _sum(_logistic(const(6.0), 2.0, 9.0, -1.8), const(1.0))),
        Law("logistic_peak", _logistic(_XX, 1.0, 0.05, 1.3)),
        Law("logistic_x_below", _over(const(8.0), _sum(X, _times(12.0, _scaled_exp(-1.5))))),
        Law("logistic_square_below", _over(const(8.0), _sum(_XX, _times(12.0, _scaled_exp(-1.0))))),
        Law(
            "logistic_line_below",
            _over(const(6.0), _sum(const(1.0), X, _times(0.1, node("exp", X)))),
        ),
        Law("logistic_line_above", _logistic(_minus(const(6.0), X), 1.0, 15.0, -2.0)),
        Law("logistic_x_falling", _logistic(_times(4.0, X), 1.0, 0.05, 1.2)),
    ),
}

# Candidates that earlier phases ran on under other names. They can never be test laws.
USED = frozenset({"exp_two_rates", "exp_line", "exp_bell", "log_square"})

# The first two laws per family that passed the screening, with the family of each.
BALANCED_DEV: dict[str, str] = {
    "exp_two_rates": "exponential",
    "exp_line": "exponential",
    "pow_inverse_line": "power",
    "pow_decay": "power",
    "log_square": "logarithmic",
    "log_squared_line": "logarithmic",
    "poly_cubic": "polynomial",
    "poly_quartic": "polynomial",
    "logistic_times_x": "logistic",
    "logistic_peak": "logistic",
}

# The next two per family that no earlier phase ran. Only the final test of phase 4 may use them.
BALANCED_TEST: dict[str, str] = {
    "exp_growth_line": "exponential",
    "exp_square": "exponential",
    "pow_two": "power",
    "pow_x_over": "power",
    "log_ratio": "logarithmic",
    "log_over_square": "logarithmic",
    "poly_three_roots": "polynomial",
    "poly_quartic_cubic": "polynomial",
    "logistic_x_below": "logistic",
    "logistic_x_falling": "logistic",
}

# Development laws of docs/true-derivatives-plan.md, written before any search ran on them.
_FROM_NINE = _minus(_XX, const(9.0))

CEILING_LAWS: dict[str, Law] = {
    law.name: law
    for law in (
        Law("cooling", _sum(const(2.0), _times(6.0, _scaled_exp(-0.7)))),
        Law("decay_and_log", _sum(_times(3.0, _scaled_exp(-0.5)), _times(2.0, _LOG))),
        Law("power_over_line", _over(_times(3.0, _power(1.8)), _sum(const(2.0), X))),
        Law("inverse_root_square", _sum(_times(6.0, _power(-0.5)), _times(0.3, _XX))),
        Law("log_shifted", _times(3.0, node("log", _sum(const(1.0), _times(2.0, X))))),
        Law("log_damped", _times(5.0, _LOG, _scaled_exp(-0.4))),
        Law("double_well", _times(0.1, _FROM_NINE, _FROM_NINE)),
        Law("rational_peak", _over(_times(5.0, X), _sum(const(1.0), _XX))),
        Law("gompertz", _times(5.0, node("exp", _times(-4.0, _scaled_exp(-0.9))))),
        Law("planck", _over(_XX, _minus(_scaled_exp(0.6), const(1.0)))),
    )
}

LAWS: dict[str, Law] = (
    DEV_LAWS
    | HARD_LAWS
    | {law.name: law for laws in CANDIDATES.values() for law in laws}
    | CEILING_LAWS
)


def make_data(law: Law, rng: np.random.Generator, noise: float = 0.0) -> Data:
    """The holdout takes the highest x values, so it measures reach beyond train."""
    x = np.sort(rng.uniform(X_LOW, X_HIGH, N_TRAIN + N_HOLDOUT + N_VALIDATION))
    y = evaluate(law.expr, x)
    y = y + rng.normal(0.0, noise * np.std(y), len(x))
    lower = rng.permutation(N_TRAIN + N_VALIDATION)
    train, validation = np.sort(lower[:N_TRAIN]), np.sort(lower[N_TRAIN:])
    holdout = np.arange(N_TRAIN + N_VALIDATION, len(x))
    x_test = np.concatenate(
        [
            rng.uniform(X_LOW, X_HIGH, N_TEST_PART),
            # 1 - random() lies in (0, 1], which keeps X_HIGH itself out.
            X_HIGH + (X_EXTRAPOLATE - X_HIGH) * (1.0 - rng.random(N_TEST_PART)),
        ]
    )
    return Data(
        train=Split(x[train], y[train]),
        holdout=Split(x[holdout], y[holdout]),
        validation=Split(x[validation], y[validation]),
        test=Split(x_test, evaluate(law.expr, x_test)),
    )
