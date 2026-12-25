"""Phase 3: does it matter how the budget is split between hypotheses?"""

import argparse
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from itertools import product

import numpy as np

from physlaw.allocator import favor, weights, z_scores
from physlaw.families import FAMILIES
from physlaw.gate import RunResult, judge
from physlaw.phase2 import Interval, paired_interval
from physlaw.portfolio import Allocate, Portfolio, RoundLog
from physlaw.tasks import LAWS, make_data

FIRST_ARMS = ("uniform", "softmax", "oracle")
OWN_ARMS = ("uniform_own", "oracle_own")  # each family has its own operators
ARMS = FIRST_ARMS + OWN_ARMS
EPSILON = 0.2
NOISE_LEVELS = (0.0, 0.01)
COMPARISONS = (
    ("softmax", "uniform"),
    ("oracle", "uniform"),
    ("uniform_own", "uniform"),
    ("oracle_own", "uniform"),
    ("oracle_own", "uniform_own"),
)
# The value is the family the oracle favors.
POOLED = {
    "power_log": "logarithmic",
    "gaussian": "exponential",
    "two_exponentials": "exponential",
    "exponential_linear": "exponential",
}
# Hill belongs to no family, so it stays out of the gate. Logistic is the closest in shape.
REPORTED = {"hill": "logistic"}
FAVORED = POOLED | REPORTED

Key = tuple[str, str, int, float]  # arm, law, seed, noise


def allocation(arm: str, law: str, tau: float | None) -> Allocate:
    k = len(FAMILIES)
    if arm in ("uniform", "uniform_own"):
        return lambda fitness: np.full(k, 1 / k)
    if arm == "softmax":
        return lambda fitness: weights(z_scores(fitness), EPSILON, tau)
    if arm in ("oracle", "oracle_own"):
        return lambda fitness: favor(FAMILIES.index(FAVORED[law]), k, EPSILON)
    raise ValueError(f"unknown arm {arm!r}")


def run_arm(
    arm: str, law: str, seed: int, noise: float, budget: int, tau: float | None
) -> tuple[RunResult, list[RoundLog]]:
    data = make_data(LAWS[law], np.random.default_rng([seed, 0]), noise)
    portfolio = Portfolio(
        data, budget, seed, allocation(arm, law, tau), own_operators=arm in OWN_ARMS
    )
    portfolio.run()
    return judge(law, seed, portfolio.best, portfolio.history, data), portfolio.log


def pooled_difference(
    results: dict[Key, RunResult], arm: str, seeds: list[int], baseline: str = "uniform"
) -> dict[str, list[float]]:
    """Recovery, arm minus baseline, per pooled law and seed, averaged over noise levels."""

    def difference(law: str, seed: int, noise: float) -> float:
        a, b = (results[name, law, seed, noise].recovered for name in (arm, baseline))
        return float(a) - float(b)

    return {
        law: [float(np.mean([difference(law, s, n) for n in NOISE_LEVELS])) for s in seeds]
        for law in POOLED
    }


def _above_zero(interval: Interval) -> bool:
    """A bound of exactly 0 fails, also when float averaging leaves it at about 1e-18."""
    return interval[1] > 1e-9


def gate_passes(oracle: Interval) -> bool:
    return _above_zero(oracle)


def own_gate_passes(against_today: Interval, against_new: Interval) -> bool:
    """Beating only the new uniform could mean that own operators weakened it."""
    return _above_zero(against_today) and _above_zero(against_new)


def _left_family(log: list[RoundLog]) -> bool:
    """Whether the leading population's best formula has lost its family's shape."""
    last = log[-1]
    fitness = [-1.0 if f is None else f for f in last.fitness]
    leader = fitness.index(max(fitness))
    return not last.in_family[leader]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m physlaw.phase3", description=__doc__)
    parser.add_argument("--seeds", type=int, nargs="+", required=True)
    parser.add_argument("--budget", type=int, default=100_000, help="evaluations per run")
    parser.add_argument("--tau", type=float, help="softmax temperature")
    parser.add_argument("--jobs", type=int, default=4, help="parallel processes")
    parser.add_argument("--arms", nargs="+", choices=ARMS, default=list(FIRST_ARMS))
    parser.add_argument("--log", help="write every round of every run here, as JSON lines")
    args = parser.parse_args(argv)
    arms = [a for a in ARMS if a in args.arms]
    if "softmax" in arms and not (args.tau and args.tau > 0):
        parser.error("the softmax arm needs --tau above 0")
    if "oracle" in arms and "oracle_own" in arms:
        parser.error("oracle and oracle_own belong to different gates; run them separately")
    if args.jobs < 1 or args.budget < 1 or min(args.seeds) < 0:
        parser.error("--jobs and --budget must be at least 1, and seeds cannot be negative")
    if args.log and os.path.exists(args.log):
        parser.error(f"{args.log} already exists; choose another name")
    seeds = list(dict.fromkeys(args.seeds))

    keys: list[Key] = list(product(arms, FAVORED, seeds, NOISE_LEVELS))
    n = len(keys)
    results: dict[Key, RunResult] = {}
    logs: dict[Key, list[RoundLog]] = {}
    out = open(args.log, "x") if args.log else None
    with ProcessPoolExecutor(args.jobs) as pool:
        runs = pool.map(run_arm, *zip(*keys), [args.budget] * n, [args.tau] * n)
        for key, (r, log) in zip(keys, runs):
            results[key], logs[key] = r, log
            arm, law, seed, noise = key
            status = "undecided" if r.undecided else "missed"
            if r.recovered:
                status = f"recovered at {r.evals_to_recovery}"
            print(f"{noise:<5g} {arm:<11} {law:<18} seed {seed:<4} {status:<22} {r.expression}",
                  flush=True)
            if out:
                row = {"arm": arm, "noise": noise, **asdict(r), "rounds": [asdict(e) for e in log]}
                print(json.dumps(row), file=out, flush=True)
    if out:
        out.close()

    for noise in NOISE_LEVELS:
        print(f"\nnoise {noise:g}: recovered runs of {len(seeds)}")
        print(" " * 12, *(f"{law:>18}" for law in FAVORED))
        for arm in arms:
            counts = (sum(results[arm, law, s, noise].recovered for s in seeds) for law in FAVORED)
            print(f"{arm:<12}", *(f"{c:>18}" for c in counts))

    print()
    for arm in arms:
        runs = [k for k in keys if k[0] == arm and k[1] in POOLED]
        pooled = [results[k].recovered for k in runs]
        left = [_left_family(logs[k]) for k in runs]
        spent = np.array([logs[k][-1].spent for k in runs])
        shares = (spent / spent.sum(axis=1, keepdims=True)).mean(axis=0)
        print(f"{arm}: pooled laws only: recovery {np.mean(pooled):.3f}, "
              f"final formula outside its family {np.mean(left):.0%}, mean share "
              + ", ".join(f"{f} {s:.0%}" for f, s in zip(FAMILIES, shares)))

    def compare(arm: str, baseline: str) -> Interval:
        mean, low, high = interval = paired_interval(
            pooled_difference(results, arm, seeds, baseline), np.random.default_rng(0), level=0.95
        )
        print(f"recovery {arm} - {baseline} = {mean:+.3f} "
              f"(95% interval {low:+.3f} to {high:+.3f})")
        return interval

    print()
    intervals = {
        (arm, baseline): compare(arm, baseline)
        for arm, baseline in COMPARISONS
        if arm in arms and baseline in arms
    }
    today = intervals.get(("oracle_own", "uniform"))
    new = intervals.get(("oracle_own", "uniform_own"))
    if ("oracle", "uniform") in intervals:
        passed = gate_passes(intervals["oracle", "uniform"])
    elif today and new:
        passed = own_gate_passes(today, new)
    else:
        return 0
    print("PASS" if passed else "FAIL")
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
