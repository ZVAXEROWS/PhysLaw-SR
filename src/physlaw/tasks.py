"""Development laws and the data splits drawn from them."""

from dataclasses import dataclass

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

LAWS: dict[str, Law] = DEV_LAWS | HARD_LAWS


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
