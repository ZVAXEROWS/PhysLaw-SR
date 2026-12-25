"""Phase 4: does advice split the budget between hypotheses better than a formula does?"""

import argparse
import json
import os
import sys
from collections.abc import Iterable
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass
from itertools import product

import numpy as np

from physlaw.advice import rule_advice
from physlaw.allocator import weights, z_scores
from physlaw.expr import Node, evaluate
from physlaw.families import FAMILIES
from physlaw.fitness import nmse, y_scale
from physlaw.gate import judge
from physlaw.phase2 import Interval, paired_interval
from physlaw.phase3 import NOISE_LEVELS, above_zero
from physlaw.portfolio import Advise, Allocate, Portfolio
from physlaw.tasks import (
    BALANCED_DEV,
    BALANCED_TEST,
    LAWS,
    N_TEST_PART,
    Data,
    Split,
    make_data,
)

ARMS = ("uniform", "uniform_own", "softmax", "llm_only", "combined", "shuffled", "rule")
EQUAL_ARMS = ("uniform", "uniform_own")
LLM_ARMS = ("llm_only", "combined", "shuffled")
READY_ARMS = tuple(a for a in ARMS if a not in LLM_ARMS)  # the LLM client is stage C
DELTA = 0.05
# The first three and the last decide the main claim and its use in practice.
COMPARISONS = (
    ("combined", "softmax"),
    ("combined", "shuffled"),
    ("combined", "rule"),
    ("combined", "uniform"),
    ("rule", "softmax"),
    ("softmax", "uniform_own"),
    ("softmax", "uniform"),
    ("uniform_own", "uniform"),
)
REPORTED = "hill"  # belongs to no family, so it is not pooled

Row = dict[str, object]


@dataclass(frozen=True)
class Settings:
    epsilon: float
    tau: float = 1.0  # not used by llm_only
    beta: float = 0.0


# Chosen by `tune` on the development laws. Shuffled takes the setting of combined.
TUNED: dict[str, Settings] = {
    "softmax": Settings(0.4, 0.25),
    "rule": Settings(0.4, 0.25, 6.0),
}


def grid(arm: str, tau: float | None = None) -> list[Settings]:
    """Six settings per arm. tau is the best one of the softmax arm."""
    floors = (0.2, 0.4)
    if arm == "softmax":
        return [Settings(e, t) for t in (0.25, 0.5, 1.0) for e in floors]
    if arm == "llm_only":
        return [Settings(e, beta=b) for b in (1.0, 2.0, 4.0) for e in floors]
    if arm in ("rule", "combined"):
        if not tau:
            raise ValueError(f"{arm} is tuned at the tau of softmax")
        return [Settings(e, tau, b / tau) for b in (0.75, 1.5, 3.0) for e in floors]
    raise ValueError(f"{arm} has nothing to tune")


def choose(wins: dict[Settings, int]) -> Settings:
    """Most recovered runs. On a tie: larger floor, larger tau, smaller beta."""
    return max(wins, key=lambda s: (wins[s], s.epsilon, s.tau, -s.beta))


def verdict(interval: Interval, delta: float = DELTA) -> str:
    _, low, high = interval
    inside = low > -delta + 1e-9 and high < delta - 1e-9
    if above_zero(interval):
        return "win, too small to matter" if inside else "win"
    if high < -1e-9:
        return "loss"
    return "equivalent" if inside else "inconclusive"


def _allocation(arm: str, s: Settings | None) -> Allocate:
    k = len(FAMILIES)
    if arm in EQUAL_ARMS:
        return lambda fitness: np.full(k, 1 / k)
    if arm == "softmax":
        return lambda fitness: weights(z_scores(fitness), s.epsilon, s.tau)
    if arm == "llm_only":
        return lambda fitness, a: weights(np.zeros(k), s.epsilon, s.tau, s.beta, a)
    return lambda fitness, a: weights(z_scores(fitness), s.epsilon, s.tau, s.beta, a)


def _advisor(arm: str, seed: int, advise: Advise | None) -> Advise | None:
    if arm == "rule":
        return rule_advice
    if arm not in LLM_ARMS:
        return None
    if advise is None:
        raise ValueError(f"{arm} needs an advisor")
    if arm != "shuffled":
        return advise
    order = np.random.default_rng([seed, 2]).permutation(len(FAMILIES))
    return lambda evidence: np.asarray(advise(evidence))[order]


def run_arm(
    arm: str,
    law: str,
    seed: int,
    noise: float,
    budget: int,
    settings: Settings | None = None,
    advise: Advise | None = None,
    final: bool = False,
) -> Row:
    """One run, as a row that is valid JSON."""
    if arm not in ARMS:
        raise ValueError(f"unknown arm {arm!r}")
    if law in BALANCED_TEST and not final:
        raise ValueError(f"{law} is a test law: it needs --final")
    if arm not in EQUAL_ARMS and settings is None:
        raise ValueError(f"{arm} needs settings")
    data = make_data(LAWS[law], np.random.default_rng([seed, 0]), noise)
    portfolio = Portfolio(
        data,
        budget,
        seed,
        _allocation(arm, settings),
        own_operators=arm != "uniform",
        advise=_advisor(arm, seed, advise),
    )
    portfolio.run()
    best = portfolio.best.expr if portfolio.best else None
    return {
        "arm": arm,
        "settings": asdict(settings) if settings else None,
        "noise": noise,
        "budget": budget,
        **asdict(judge(law, seed, portfolio.best, portfolio.history, data)),
        **_errors(best, data),
        "rounds": [asdict(r) for r in portfolio.log],
    }


def _errors(best: Node | None, data: Data) -> Row:
    """The first part of the test split lies inside the range of x, the rest beyond it."""

    def error(part: slice) -> float | None:
        if best is None:
            return None
        s = Split(data.test.x[part], data.test.y[part])
        value = nmse(evaluate(best, s.x), s.y, y_scale(data.train))
        return value if np.isfinite(value) else None

    return {
        "size": best.size if best else None,
        "test_error": error(slice(None, N_TEST_PART)),
        "extrapolation_error": error(slice(N_TEST_PART, None)),
    }


def differences(rows: list[Row], arm: str, baseline: str, laws: Iterable[str]) -> dict:
    """Recovery, arm minus baseline, per law and seed, averaged over noise levels."""
    won = {(r["arm"], r["law"], r["seed"], r["noise"]): r["recovered"] for r in rows}
    seeds = sorted({r["seed"] for r in rows})
    return {
        law: [
            float(np.mean([float(won[arm, law, s, n]) - float(won[baseline, law, s, n])
                           for n in NOISE_LEVELS]))
            for s in seeds
        ]
        for law in laws
    }


def _run_all(jobs: list[tuple], processes: int, log: str) -> list[Row]:
    rows = []
    with open(log, "x") as out, ProcessPoolExecutor(processes) as pool:
        for row in pool.map(run_arm, *zip(*jobs)):
            rows.append(row)
            print(json.dumps(row, allow_nan=False), file=out, flush=True)
    return rows


def _report_tuning(rows: list[Row], settings: list[Settings]) -> None:
    wins = {}
    print(f"{'epsilon':>8}{'tau':>7}{'beta':>7}{'clean':>7}{'noisy':>7}{'all':>6}"
          f"  of {len(rows) // len(settings)}")
    for s in settings:
        mine = [r for r in rows if r["settings"] == asdict(s)]
        clean = sum(r["recovered"] for r in mine if r["noise"] == 0)
        wins[s] = sum(r["recovered"] for r in mine)
        print(f"{s.epsilon:>8g}{s.tau:>7g}{s.beta:>7g}{clean:>7}{wins[s] - clean:>7}{wins[s]:>6}")
    print(f"runs {len(rows)}, undecided {sum(r['undecided'] for r in rows)}")
    print(f"chosen: {choose(wins)}")


def _report_final(rows: list[Row], arms: list[str], laws: list[str], final: bool) -> None:
    print("final test" if final else "rehearsal on development laws: decides nothing")
    for noise in NOISE_LEVELS:
        print(f"\nnoise {noise:g}: recovered runs")
        print(f"{'law':<22}", *(f"{a:>12}" for a in arms))
        for law in [*laws, REPORTED] if final else laws:
            counts = (
                sum(r["recovered"] for r in rows
                    if (r["arm"], r["law"], r["noise"]) == (a, law, noise))
                for a in arms
            )
            print(f"{law:<22}", *(f"{c:>12}" for c in counts))
    print(f"\nruns {len(rows)}, undecided {sum(r['undecided'] for r in rows)}")
    for arm, baseline in COMPARISONS:
        if arm in arms and baseline in arms:
            d = differences(rows, arm, baseline, laws)
            mean, low, high = i = paired_interval(d, np.random.default_rng(0), level=0.95)
            print(f"recovery {arm} - {baseline} = {mean:+.3f} "
                  f"(95% interval {low:+.3f} to {high:+.3f}): {verdict(i)}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m physlaw.phase4", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    tune = commands.add_parser("tune", help="try six settings of one arm, development laws only")
    tune.add_argument("arm", choices=("softmax", "rule"))
    tune.add_argument("--tau", type=float, help="the tau chosen for softmax")
    test = commands.add_parser("final", help="compare arms; development laws unless --final")
    test.add_argument("--arms", nargs="+", choices=READY_ARMS, default=list(READY_ARMS))
    test.add_argument("--final", action="store_true", help="use the test laws, which is done once")
    for p in (tune, test):
        p.add_argument("--seeds", type=int, nargs="+", required=True)
        p.add_argument("--budget", type=int, default=100_000, help="evaluations per run")
        p.add_argument("--jobs", type=int, default=4, help="parallel processes")
        p.add_argument("--log", required=True, help="write every run here, as JSON lines")
    args = parser.parse_args(argv)
    if args.jobs < 1 or args.budget < 1 or min(args.seeds) < 0:
        parser.error("--jobs and --budget must be at least 1, and seeds cannot be negative")
    if os.path.exists(args.log):
        parser.error(f"{args.log} already exists; choose another name")
    seeds = list(dict.fromkeys(args.seeds))

    if args.command == "tune":
        if args.arm == "rule" and not (args.tau and args.tau > 0):
            parser.error("rule needs --tau above 0")
        settings = grid(args.arm, args.tau)
        jobs = [
            (args.arm, law, seed, noise, args.budget, s)
            for s, law, seed, noise in product(settings, BALANCED_DEV, seeds, NOISE_LEVELS)
        ]
        _report_tuning(_run_all(jobs, args.jobs, args.log), settings)
        return 0

    arms = [a for a in ARMS if a in args.arms]
    missing = [a for a in arms if a not in EQUAL_ARMS and a not in TUNED]
    if missing:
        parser.error(f"not tuned yet: {', '.join(missing)}")
    laws = list(BALANCED_TEST if args.final else BALANCED_DEV)
    jobs = [
        (arm, law, seed, noise, args.budget, TUNED.get(arm), None, args.final)
        for arm, law, seed, noise in product(
            arms, [*laws, REPORTED] if args.final else laws, seeds, NOISE_LEVELS
        )
    ]
    _report_final(_run_all(jobs, args.jobs, args.log), arms, laws, args.final)
    return 0


if __name__ == "__main__":
    sys.exit(main())
