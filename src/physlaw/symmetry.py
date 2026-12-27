"""Is a measured function even or odd, up to a constant and a straight line?

f'' forgets a + b·x, so its parity is that of f without them. The same can be had from the values:
take the straight line out of the odd part and the constant out of the even part. Three detectors
measure the share of the odd part, and get their thresholds from random functions only.
"""

from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass

import numpy as np

from physlaw import curvature as cv
from physlaw.tasks import Split

REACH = 4.0  # x runs from -REACH to REACH
N_FIT, N_STOP = 60, 20
SMOOTHERS = ("spline", "network")
DETECTORS = ("values", "affine", "bend")  # raw values, values without a + b·x, f''
CALIBRATION, CALIBRATION_NOISE = 300, (0.0, 0.03, 0.1)
CALIBRATION_SEED = 7690


@dataclass(frozen=True)
class SymmetryLaw:
    f: Callable[[np.ndarray], np.ndarray]
    parity: str  # even, odd or neither, up to a + b·x
    shifted: bool = False  # a + b·x hides the parity from the raw values


SYMMETRY_LAWS: dict[str, SymmetryLaw] = {
    "square": SymmetryLaw(lambda x: x**2, "even"),
    "cosine": SymmetryLaw(np.cos, "even"),
    "bell": SymmetryLaw(lambda x: 3 * np.exp(-(x**2) / 2), "even"),
    "double_well": SymmetryLaw(lambda x: 0.1 * x**4 - x**2, "even"),
    "square_line": SymmetryLaw(lambda x: x**2 + 3 * x, "even", True),
    "cosh_line": SymmetryLaw(lambda x: np.cosh(x / 2) - x, "even", True),
    "cube": SymmetryLaw(lambda x: x**3, "odd"),
    "sine": SymmetryLaw(np.sin, "odd"),
    "saturation": SymmetryLaw(np.tanh, "odd"),
    "rational": SymmetryLaw(lambda x: x / (1 + x**2), "odd"),
    "logistic": SymmetryLaw(lambda x: 4 / (1 + np.exp(-1.5 * x)), "odd", True),
    "cubic_offset": SymmetryLaw(lambda x: 0.2 * x**3 - x + 5, "odd", True),
    "exponential": SymmetryLaw(lambda x: np.exp(0.5 * x), "neither"),
    "decay": SymmetryLaw(lambda x: 2.5 * np.exp(-0.6 * x), "neither"),
    "shifted_bell": SymmetryLaw(lambda x: 3 * np.exp(-((x - 1.5) ** 2) / 2), "neither"),
    "square_cube": SymmetryLaw(lambda x: x**2 + 0.3 * x**3, "neither"),
    "sine_square": SymmetryLaw(lambda x: 2 * np.sin(x) + 0.3 * x**2, "neither"),
    "shifted_logistic": SymmetryLaw(lambda x: 4 / (1 + np.exp(-2 * (x - 1.5))), "neither"),
}


def sample(f: Callable[[np.ndarray], np.ndarray], seed: int, noise: float) -> tuple[Split, Split]:
    """Points to learn from and points to stop on. They are random, never mirrored."""
    rng = np.random.default_rng([seed, 0])
    x = rng.uniform(-REACH, REACH, N_FIT + N_STOP)
    y = f(x)
    y = y + rng.normal(0.0, noise * np.std(y), len(x))
    order = np.argsort(x[:N_FIT])
    return Split(x[:N_FIT][order], y[:N_FIT][order]), Split(x[N_FIT:], y[N_FIT:])


def share_odd(smoother: str, train: Split, stop: Split, seed: int) -> dict[str, float]:
    """Power of the odd part over the power of both, one number per detector."""
    if smoother == "spline":
        curve = cv.spline(train, stop)
    else:
        curve, _ = cv.fit_chosen(train, stop, np.random.default_rng([seed, 7]), "bend")
    edge = 0.92 * min(-train.x.min(), train.x.max())  # derivatives are poor at the ends
    x = np.linspace(edge / 50, edge, 50)
    (f, _, bend), (g, _, back) = curve(x), curve(-x)
    even, odd = (f + g) / 2, (f - g) / 2
    return {
        "values": _share(even, odd),
        "affine": _share(even - even.mean(), odd - x * (x @ odd) / (x @ x)),
        "bend": _share((bend + back) / 2, (bend - back) / 2),
    }


def _share(even: np.ndarray, odd: np.ndarray) -> float:
    e, o = float(even @ even), float(odd @ odd)
    return o / (e + o) if e + o > 0 else 0.5


def verdict_of(share: float, cut: float) -> str:
    return "even" if share < cut else "odd" if share > 1 - cut else "neither"


def random_function(seed: int) -> tuple[Callable[[np.ndarray], np.ndarray], str]:
    """A smooth even, odd or mixed function, plus a random constant and line half of the time."""
    rng = np.random.default_rng([seed, 8])
    parity = ("even", "odd", "neither")[seed % 3]
    rates, sizes = rng.uniform(0.3, 1.6, 6), rng.normal(size=6)
    mix = {"even": (1.0, 0.0), "odd": (0.0, 1.0)}.get(parity) or (1.0, rng.uniform(0.4, 2.5))
    a, b = rng.normal(scale=2, size=2) if rng.random() < 0.5 else (0.0, 0.0)


    def f(x: np.ndarray) -> np.ndarray:
        grid = np.linspace(-REACH, REACH, 201)

        def part(first: int, wave) -> np.ndarray:
            total = lambda at: sum(sizes[i] * wave(rates[i] * at) for i in range(first, first + 3))
            base = total(grid)
            rest = base - np.polyval(np.polyfit(grid, base, 1), grid)
            return total(x) / np.sqrt(np.mean(rest**2))

        return mix[0] * part(0, np.cos) + mix[1] * part(3, np.sin) + a + b * x

    return f, parity


def _calibration(seed: int) -> list[tuple[str, float, str]]:
    f, parity = random_function(seed)
    train, stop = sample(f, seed, CALIBRATION_NOISE[seed // 3 % len(CALIBRATION_NOISE)])
    return [(f"{s} {d}", v, parity) for s in SMOOTHERS for d, v in share_odd(s, train, stop, seed).items()]


def calibrate(jobs: int, count: int = CALIBRATION) -> dict[str, float]:
    """For every detector the cut with the most right answers on random functions."""
    seeds = range(CALIBRATION_SEED * 1000, CALIBRATION_SEED * 1000 + count)
    with ProcessPoolExecutor(jobs) as pool:
        found = [r for rows in pool.map(_calibration, seeds, chunksize=5) for r in rows]
    cuts = np.geomspace(1e-4, 0.5, 60)
    result = {}
    for name in dict.fromkeys(n for n, _, _ in found):
        mine = [(v, p) for n, v, p in found if n == name]
        right = [np.mean([verdict_of(v, c) == p for v, p in mine]) for c in cuts]
        best = np.flatnonzero(np.isclose(right, max(right)))
        result[name] = float(cuts[best[len(best) // 2]])
    return result
