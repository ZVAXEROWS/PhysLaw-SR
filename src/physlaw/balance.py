"""Phase 4, stage A gate: on balanced laws, does favoring the right family beat one fixed family?"""

import argparse
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from itertools import product

import numpy as np

from physlaw.families import FAMILIES
from physlaw.gate import RunResult
from physlaw.phase2 import Interval, paired_interval
from physlaw.phase3 import NOISE_LEVELS, above_zero
from physlaw.screen import run_split
from physlaw.tasks import BALANCED_DEV

SPLITS = ("uniform", *FAMILIES)  # today's equal split, and each family favored on every law

Key = tuple[str, str, int, float]  # split, law, seed, noise


def best_constant(results: dict[Key, RunResult]) -> str:
    """The family with the most recovered runs when it is favored everywhere."""
    wins = {f: sum(r.recovered for k, r in results.items() if k[0] == f) for f in FAMILIES}
    return max(FAMILIES, key=wins.get)


def differences(
    results: dict[Key, RunResult], laws: dict[str, str], seeds: list[int], baseline: str
) -> dict[str, list[float]]:
    """Recovery, own family favored minus baseline, per law and seed, averaged over noise."""

    def recovered(split: str, law: str, seed: int) -> float:
        return float(np.mean([results[split, law, seed, n].recovered for n in NOISE_LEVELS]))

    return {
        law: [recovered(family, law, s) - recovered(baseline, law, s) for s in seeds]
        for law, family in laws.items()
    }


def balance_passes(against_uniform: Interval, against_constant: Interval) -> bool:
    return above_zero(against_uniform) and above_zero(against_constant)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m physlaw.balance", description=__doc__)
    parser.add_argument("--seeds", type=int, nargs="+", required=True)
    parser.add_argument("--budget", type=int, default=100_000, help="evaluations per run")
    parser.add_argument("--jobs", type=int, default=4, help="parallel processes")
    parser.add_argument("--log", required=True, help="write every run here, as JSON lines")
    args = parser.parse_args(argv)
    if args.jobs < 1 or args.budget < 1 or min(args.seeds) < 0:
        parser.error("--jobs and --budget must be at least 1, and seeds cannot be negative")
    if os.path.exists(args.log):
        parser.error(f"{args.log} already exists; choose another name")
    seeds = list(dict.fromkeys(args.seeds))

    keys: list[Key] = list(product(SPLITS, BALANCED_DEV, seeds, NOISE_LEVELS))
    results: dict[Key, RunResult] = {}
    splits, laws, run_seeds, noises = zip(*keys)
    with open(args.log, "x") as out, ProcessPoolExecutor(args.jobs) as pool:
        runs = pool.map(run_split, laws, splits, run_seeds, noises, [args.budget] * len(keys))
        for key, (r, log) in zip(keys, runs):
            results[key] = r
            row = {"split": key[0], "noise": key[3], **asdict(r), "rounds": [asdict(e) for e in log]}
            print(json.dumps(row), file=out, flush=True)

    for noise in NOISE_LEVELS:
        print(f"noise {noise:g}: recovered runs of {len(seeds)}")
        print(f"{'law':<22}", *(f"{s:>12}" for s in SPLITS))
        for law, family in BALANCED_DEV.items():
            counts = (sum(results[s, law, i, noise].recovered for i in seeds) for s in SPLITS)
            print(f"{law:<22}", *(f"{c:>12}" for c in counts), f"  own family: {family}")
        print()
    undecided = sum(r.undecided for r in results.values())
    print(f"runs {len(results)}, undecided {undecided}")

    def compare(baseline: str) -> Interval:
        mean, low, high = interval = paired_interval(
            differences(results, BALANCED_DEV, seeds, baseline), np.random.default_rng(0), level=0.95
        )
        print(f"recovery oracle - {baseline} = {mean:+.3f} "
              f"(95% interval {low:+.3f} to {high:+.3f})")
        return interval

    constant = best_constant(results)
    print(f"best single family favored everywhere: {constant}")
    passed = balance_passes(compare("uniform"), compare(constant))
    print("PASS" if passed else "FAIL")
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
