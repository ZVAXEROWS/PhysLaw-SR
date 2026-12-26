"""Phase 1 gate: one population must recover every simple law."""

import argparse
import sys
from collections.abc import Iterable
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from itertools import product

import numpy as np

from physlaw.constraints import Constraints
from physlaw.expr import ARITY, to_text
from physlaw.fitness import Counter
from physlaw.population import Individual, Population
from physlaw.recovery import Undecided, is_recovered
from physlaw.tasks import DEV_LAWS, LAWS, Data, make_data


@dataclass(frozen=True)
class RunResult:
    law: str
    seed: int
    recovered: bool
    evals_to_recovery: int | None
    expression: str
    undecided: bool = False


def run_one(law: str, seed: int, budget: int, noise: float = 0.0) -> RunResult:
    data = make_data(DEV_LAWS[law], np.random.default_rng([seed, 0]), noise)
    return search_and_judge(law, seed, data, budget)


def search_and_judge(
    law: str,
    seed: int,
    data: Data,
    budget: int,
    operators: tuple[str, ...] = tuple(ARITY),
    constraints: Constraints | None = None,
) -> RunResult:
    population = Population(
        data,
        Counter(budget),
        np.random.default_rng([seed, 1]),
        operators=operators,
        constraints=constraints,
    )
    population.run()
    return judge(law, seed, population.best, population.history, data)


def judge(
    law: str,
    seed: int,
    best: Individual | None,
    history: list[tuple[int, Individual]],
    data: Data,
) -> RunResult:
    """Recovered means the final formula is the law. The time is when the law first led."""
    if best is None:
        return RunResult(law, seed, False, None, "")
    target = LAWS[law]
    text = to_text(best.expr)
    try:
        if not is_recovered(best.expr, target, data.test):
            return RunResult(law, seed, False, None, text)
    except Undecided as err:
        print(f"{law} seed {seed}: recovery undecided ({err})", file=sys.stderr)
        return RunResult(law, seed, False, None, text, undecided=True)
    for spent, i in history:
        try:
            if is_recovered(i.expr, target, data.test):
                break
        except Undecided as err:
            print(f"{law} seed {seed}: skipped at {spent} ({err})", file=sys.stderr)
    return RunResult(law, seed, True, spent, text)


def recovery_rate(results: Iterable[RunResult], law: str) -> float:
    runs = [r.recovered for r in results if r.law == law]
    return sum(runs) / len(runs) if runs else 0.0


def gate_passes(results: list[RunResult]) -> bool:
    return all(recovery_rate(results, law) > 0.5 for law in DEV_LAWS)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m physlaw.gate", description=__doc__)
    parser.add_argument("--seeds", type=int, nargs="+", required=True)
    parser.add_argument("--budget", type=int, default=500_000, help="evaluations per run")
    parser.add_argument("--noise", type=float, default=0.0)
    parser.add_argument("--jobs", type=int, default=4, help="parallel processes")
    args = parser.parse_args(argv)

    seeds = list(dict.fromkeys(args.seeds))
    runs = list(product(DEV_LAWS, seeds))
    results = []
    with ProcessPoolExecutor(args.jobs) as pool:
        laws, run_seeds = zip(*runs)
        n = len(runs)
        for r in pool.map(run_one, laws, run_seeds, [args.budget] * n, [args.noise] * n):
            results.append(r)
            if r.recovered:
                status = f"recovered at {r.evals_to_recovery}"
            else:
                status = "undecided" if r.undecided else "missed"
            print(f"{r.law:<12} seed {r.seed:<4} {status:<22} {r.expression}", flush=True)

    print()
    for law in DEV_LAWS:
        print(f"{law:<12} {recovery_rate(results, law):.0%}")
    passed = gate_passes(results)
    print("PASS" if passed else "FAIL")
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
