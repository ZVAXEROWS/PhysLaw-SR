"""Phase 4, stage A: picks laws that need evolution and that the search can still find."""

import argparse
import sys
from concurrent.futures import ProcessPoolExecutor
from itertools import product

import numpy as np

from physlaw.allocator import favor
from physlaw.expr import Node
from physlaw.families import FAMILIES
from physlaw.fitness import Counter
from physlaw.fitting import fit_constants
from physlaw.gate import RunResult, judge
from physlaw.phase3 import EPSILON
from physlaw.portfolio import Portfolio, RoundLog
from physlaw.recovery import Undecided, is_recovered
from physlaw.tasks import CANDIDATES, LAWS, USED, Data, make_data

EQUAL = ("uniform", "uniform_own")  # today's families, and families with their own operators
DEVELOPMENT, TEST = 2, 2  # laws per family
FIT_EVALUATIONS = 2_000


def run_split(
    law: str, split: str, seed: int, noise: float, budget: int
) -> tuple[RunResult, list[RoundLog]]:
    """split is one of EQUAL, or the family that gets all but the floor."""
    k = len(FAMILIES)
    if split in EQUAL:
        w = np.full(k, 1 / k)
    elif split in FAMILIES:
        w = favor(FAMILIES.index(split), k, EPSILON)
    else:
        raise ValueError(f"unknown split {split!r}")
    data = make_data(LAWS[law], np.random.default_rng([seed, 0]), noise)
    portfolio = Portfolio(data, budget, seed, lambda _: w, own_operators=split != "uniform")
    portfolio.run()
    return judge(law, seed, portfolio.best, portfolio.history, data), portfolio.log


def ceiling(law: str, seed: int, noise: float) -> bool:
    """Whether the correct formula, fitted from the true constants, counts as recovered."""
    data = make_data(LAWS[law], np.random.default_rng([seed, 0]), noise)
    fitted, _ = fit_constants(
        LAWS[law].expr, data.train, Counter(FIT_EVALUATIONS), max_evals=FIT_EVALUATIONS
    )
    return _recovered(fitted, law, data)


def _recognized(law: str, seed: int) -> bool:
    data = make_data(LAWS[law], np.random.default_rng([seed, 0]))
    return _recovered(LAWS[law].expr, law, data)


def _recovered(e: Node, law: str, data: Data) -> bool:
    try:
        return is_recovered(e, LAWS[law], data.test)
    except Undecided:
        return False


def keep(recognized: bool, ceiling: int, round_one: int, equal: int, favored: int) -> bool:
    """Counts are out of 8 seeds. No rule compares the favored split with the equal one."""
    return recognized and ceiling >= 4 and round_one <= 2 and equal <= 6 and favored >= 2


def assign(kept: dict[str, list[str]]) -> tuple[dict[str, list[str]], dict[str, list[str]]]:
    """Development and test laws per family, in candidate order."""
    development, test = {}, {}
    for family, names in kept.items():
        development[family] = names[:DEVELOPMENT]
        test[family] = [n for n in names[DEVELOPMENT:] if n not in USED][:TEST]
        if len(development[family]) < DEVELOPMENT or len(test[family]) < TEST:
            raise ValueError(f"{family} has too few usable laws: {names}")
    return development, test


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m physlaw.screen", description=__doc__)
    parser.add_argument("--seeds", type=int, nargs=8, required=True, help="the rules need 8")
    parser.add_argument("--budget", type=int, default=100_000, help="evaluations per run")
    parser.add_argument("--jobs", type=int, default=4, help="parallel processes")
    parser.add_argument("--laws", nargs="+", help="screen only these candidates")
    parser.add_argument("--kept", nargs="+", default=[], help="laws an earlier screening kept")
    args = parser.parse_args(argv)
    if args.jobs < 1 or args.budget < 1 or min(args.seeds) < 0 or len(set(args.seeds)) < 8:
        parser.error("--jobs and --budget must be at least 1, and seeds 8 different numbers >= 0")

    family_of = {law.name: family for family, laws in CANDIDATES.items() for law in laws}
    laws = [law for law in family_of if args.laws is None or law in args.laws]
    named = [*(args.laws or []), *args.kept]
    if set(named) - set(family_of) or set(laws) & set(args.kept):
        parser.error("--laws and --kept need known candidates, and no law can be in both")
    checks = list(product(laws, args.seeds))
    runs = [(law, split, seed) for law, seed in checks for split in ("uniform_own", family_of[law])]
    names, splits, seeds = zip(*runs)
    n = len(runs)
    with ProcessPoolExecutor(args.jobs) as pool:
        recognized = dict(zip(checks, pool.map(_recognized, *zip(*checks))))
        ceilings = dict(zip(checks, pool.map(ceiling, *zip(*checks), [0.01] * len(checks))))
        results = {}
        done = pool.map(run_split, names, splits, seeds, [0.0] * n, [args.budget] * n)
        for run, outcome in zip(runs, done):
            results[run] = outcome
            print(*run, outcome[0].evals_to_recovery, outcome[0].expression,
                  file=sys.stderr, flush=True)

    passed = set(args.kept)
    print(f"{'law':<22}{'recognized':>11}{'ceiling':>9}{'round 1':>9}{'equal':>7}{'favored':>9}")
    for law in laws:
        equal = [results[law, "uniform_own", s] for s in args.seeds]
        counts = dict(
            recognized=all(recognized[law, s] for s in args.seeds),
            ceiling=sum(ceilings[law, s] for s in args.seeds),
            round_one=sum(
                r.recovered and r.evals_to_recovery <= sum(log[0].spent) for r, log in equal
            ),
            equal=sum(r.recovered for r, _ in equal),
            favored=sum(results[law, family_of[law], s][0].recovered for s in args.seeds),
        )
        if keep(**counts):
            passed.add(law)
        c = list(counts.values())
        print(f"{law:<22}{str(c[0]):>11}{c[1]:>9}{c[2]:>9}{c[3]:>7}{c[4]:>9}"
              f"  {'keep' if keep(**counts) else 'drop'}")
    print()
    kept = {f: [law.name for law in c if law.name in passed] for f, c in CANDIDATES.items()}
    for family, names in kept.items():
        print(f"{family}: {len(names)} kept: {', '.join(names)}")
    try:
        development, test = assign(kept)
    except ValueError as err:
        print(f"STOP: {err}")
        return 1
    print(f"development: {development}\ntest: {test}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
