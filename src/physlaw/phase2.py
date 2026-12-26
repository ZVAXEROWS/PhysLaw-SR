"""Phase 2 gate: do operator weights and constraints beat the phase 1 search?"""

import argparse
import math
import sys
from collections import Counter as Tally
from concurrent.futures import ProcessPoolExecutor
from itertools import product

import numpy as np

from physlaw.expr import ARITY
from physlaw.fingerprint import measure
from physlaw.gate import RunResult, search_and_judge
from physlaw.search_space import choose_operators
from physlaw.tasks import DEV_LAWS, HARD_LAWS, LAWS, Data, make_data

ARMS = ("phase1", "operators", "constraints", "both")
NOISE_LEVELS = (0.0, 0.01)
LAW_SETS = {"easy": DEV_LAWS, "hard": HARD_LAWS}
RESAMPLES = 10_000

Interval = tuple[float, float, float]


def _data(law: str, seed: int, noise: float) -> Data:
    return make_data(LAWS[law], np.random.default_rng([seed, 0]), noise)


def run_arm(arm: str, law: str, seed: int, noise: float, budget: int) -> RunResult:
    if arm not in ARMS:
        raise ValueError(f"unknown arm {arm!r}")
    data = _data(law, seed, noise)
    operators, constraints = tuple(ARITY), None
    if arm in ("operators", "both"):
        operators = choose_operators(measure(data.train)).operators
    if arm in ("constraints", "both"):
        constraints = LAWS[law].constraints
    return search_and_judge(law, seed, data, budget, operators, constraints)


def paired_interval(
    differences: dict[str, list[float]], rng: np.random.Generator, level: float = 0.975
) -> Interval:
    """Mean over laws with a bootstrap interval that resamples seeds within each law."""
    values = [np.asarray(d, dtype=float) for d in differences.values()]
    draws = np.mean(
        [rng.choice(v, (RESAMPLES, len(v))).mean(axis=1) for v in values], axis=0
    )
    low, high = np.quantile(draws, [(1 - level) / 2, (1 + level) / 2])
    return float(np.mean([v.mean() for v in values])), float(low), float(high)


def general_interval(
    differences: dict[str, list[float]], rng: np.random.Generator, level: float = 0.95
) -> Interval:
    """Like paired_interval, but the laws are resampled too: would it hold for other laws?"""
    x = np.array(list(differences.values()), dtype=float)
    laws = rng.integers(len(x), size=(RESAMPLES, len(x), 1))
    seeds = rng.integers(x.shape[1], size=(RESAMPLES, *x.shape))
    low, high = np.quantile(
        x[laws, seeds].mean(axis=(1, 2)), [(1 - level) / 2, (1 + level) / 2]
    )
    return float(x.mean()), float(low), float(high)


def gate_passes(speed: Interval, noisy: Interval) -> bool:
    """speed: ln(evaluations, both / phase1), clean. noisy: recovery, both - phase1."""
    return speed[2] < 0 or noisy[1] > 0


def _evaluations(r: RunResult, budget: int) -> int:
    return r.evals_to_recovery if r.recovered else budget


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m physlaw.phase2", description=__doc__)
    parser.add_argument("--seeds", type=int, nargs="+", required=True)
    parser.add_argument("--budget", type=int, default=500_000, help="evaluations per run")
    parser.add_argument("--jobs", type=int, default=4, help="parallel processes")
    parser.add_argument("--laws", choices=LAW_SETS, default="easy")
    parser.add_argument("--arms", nargs="+", choices=ARMS, default=list(ARMS))
    args = parser.parse_args(argv)
    if not {"phase1", "both"} <= set(args.arms):
        parser.error("--arms must include phase1 and both, which the gate compares")
    laws, arms = list(LAW_SETS[args.laws]), [a for a in ARMS if a in args.arms]
    seeds = list(dict.fromkeys(args.seeds))

    keys = list(product(arms, laws, seeds, NOISE_LEVELS))
    results = {}
    with ProcessPoolExecutor(args.jobs) as pool:
        for key, r in zip(keys, pool.map(run_arm, *zip(*keys), [args.budget] * len(keys))):
            results[key] = r
            arm, law, seed, noise = key
            status = "undecided" if r.undecided else "missed"
            if r.recovered:
                status = f"recovered at {r.evals_to_recovery}"
            print(f"{noise:<5g} {arm:<12} {law:<18} seed {seed:<4} {status:<22} {r.expression}",
                  flush=True)

    for noise in NOISE_LEVELS:
        print(f"\nnoise {noise:g}: recovered runs of {len(seeds)}, (mean evaluations)")
        print(" " * 12, *(f"{law:>19}" for law in laws))
        for arm in arms:
            cells = []
            for law in laws:
                rs = [results[arm, law, s, noise] for s in seeds]
                mean = math.exp(np.mean([math.log(_evaluations(r, args.budget)) for r in rs]))
                cells.append(f"{sum(r.recovered for r in rs)} ({mean:.0f})")
            print(f"{arm:<12}", *(f"{c:>19}" for c in cells))
        for law in laws:
            verdicts = Tally(
                choose_operators(measure(_data(law, s, noise).train)).verdict for s in seeds
            )
            print(f"  {law}: " + ", ".join(f"{v} {n}" for v, n in verdicts.most_common()))

    def compare(noise, difference) -> Interval:
        pairs = {
            law: [
                difference(results["both", law, s, noise], results["phase1", law, s, noise])
                for s in seeds
            ]
            for law in laws
        }
        return paired_interval(pairs, np.random.default_rng(0))

    speed = compare(
        0.0,
        lambda a, b: math.log(_evaluations(a, args.budget) / _evaluations(b, args.budget)),
    )
    noisy = compare(0.01, lambda a, b: float(a.recovered) - float(b.recovered))
    ratio, low, high = (math.exp(v) for v in speed)
    print(f"\nclean: evaluations both / phase1 = {ratio:.2f} (97.5% interval {low:.2f} to {high:.2f})")
    print("1% noise: recovery both - phase1 = "
          f"{noisy[0]:+.2f} (97.5% interval {noisy[1]:+.2f} to {noisy[2]:+.2f})")
    passed = gate_passes(speed, noisy)
    print("PASS" if passed else "FAIL")
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
