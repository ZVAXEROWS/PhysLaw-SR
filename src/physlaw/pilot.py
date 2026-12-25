"""Phase 4, stage C: does the model's advice name the correct family more often than chance?

This command calls a paid API. It stops at --cap, and --dry-run sends nothing.
"""

import argparse
import json
import os
import sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from dataclasses import asdict, dataclass
from itertools import product
from pathlib import Path

import numpy as np

from physlaw.advice import Evidence, Residuals, rule_advice
from physlaw.allocator import z_scores
from physlaw.families import FAMILIES
from physlaw.llm import SYSTEM, Advisor, LLMConfig, accuracy, not_signed_in, question
from physlaw.phase2 import RESAMPLES, Interval, paired_interval
from physlaw.phase3 import NOISE_LEVELS, above_zero
from physlaw.portfolio import Portfolio
from physlaw.tasks import BALANCED_DEV, BALANCED_TEST, LAWS, make_data

CHANCE = 1 / len(FAMILIES)
CALLS = 4  # questions in flight at the same time

Case = tuple[str, int, float, int]  # law, seed, noise, round


@dataclass(frozen=True)
class Snapshot:
    law: str
    seed: int
    noise: float
    round: int
    evidence: Evidence
    fitness: list[float | None]  # for the report. The model never sees it


def snapshots(law: str, seed: int, noise: float, budget: int) -> list[Snapshot]:
    """What an advisor would see during a uniform_own run."""
    if law in BALANCED_TEST:
        raise ValueError(f"{law} is a test law")
    k = len(FAMILIES)
    portfolio = Portfolio(
        make_data(LAWS[law], np.random.default_rng([seed, 0]), noise),
        budget,
        seed,
        lambda fitness, advice: np.full(k, 1 / k),
        own_operators=True,
        advise=lambda e: np.zeros(k),
    )
    portfolio.run()
    return [
        Snapshot(law, seed, noise, now.round, now.evidence, before.fitness)
        for before, now in zip(portfolio.log, portfolio.log[1:])
        if now.evidence is not None
    ]


def evidence_from(row: dict) -> Evidence:
    """The inverse of asdict, after JSON."""
    residuals = (r | {"averages": r["averages"] and tuple(r["averages"])} for r in row["residuals"])
    return Evidence(tuple(Residuals(**r) for r in residuals), row["shape"])


def repeats(n: int) -> list[int]:
    """The tenth of the snapshots that is asked a second time."""
    return sorted(np.random.default_rng(0).permutation(n)[: n // 10].tolist())


def accuracy_interval(right: dict[Case, float], over_laws: bool = False) -> Interval:
    """Accuracy minus chance. Seeds are resampled within each law, and with over_laws the laws too.

    Without over_laws the result speaks about these laws only: an advisor that always gives one law
    the same family, for a wrong reason, can look better than chance by luck.
    """
    values = defaultdict(lambda: defaultdict(list))
    for (law, seed, _, _), v in right.items():
        values[law][seed].append(v - CHANCE)
    per_seed = {law: [float(np.mean(v)) for v in s.values()] for law, s in values.items()}
    rng = np.random.default_rng(0)
    if not over_laws:
        return paired_interval(per_seed, rng, level=0.95)
    x = np.array(list(per_seed.values()))
    laws = rng.integers(len(x), size=(RESAMPLES, len(x), 1))
    seeds = rng.integers(x.shape[1], size=(RESAMPLES, *x.shape))
    low, high = np.quantile(x[laws, seeds].mean(axis=(1, 2)), [0.025, 0.975])
    return float(x.mean()), float(low), float(high)


def _report(rows: list[dict], advisor: Advisor) -> bool:
    def right(name: str) -> dict[Case, float]:
        return {(r["law"], r["seed"], r["noise"], r["round"]): r[name] for r in rows}

    def share(chosen: list[dict]) -> str:
        return f"{np.mean([r['right'] for r in chosen]):.1%}" if chosen else "-"

    print("accuracy of the model")
    for family in FAMILIES:
        print(f"  {family:<12} {share([r for r in rows if r['family'] == family])}")
    for name, values in (("noise", NOISE_LEVELS), ("round", (2, 5))):
        for v in values:
            print(f"  {name} {v:<6g} {share([r for r in rows if r[name] == v])}")

    pairs = [
        (a, s)
        for r in rows
        for a, s in zip(r["advice"], z_scores(r["fitness"]))
    ]
    if len(pairs) > 1 and all(np.ptp(v) > 0 for v in zip(*pairs)):
        print(f"correlation of advice and scores {np.corrcoef(*zip(*pairs))[0, 1]:+.2f}")
    twice = [r for r in rows if r["again"] is not None]
    if twice:
        same = np.mean([np.argmax(r["advice"]) == np.argmax(r["again"]) for r in twice])
        moved = np.mean([np.abs(np.subtract(r["advice"], r["again"])).mean() for r in twice])
        print(f"asked twice {len(twice)}: same top family {same:.0%}, mean change {moved:.2f}")
    print(f"bad answers after a retry {advisor.failed()}")
    print(f"spent ${advisor.spent():.2f} in this record, "
          f"${advisor.spent() / (len(rows) + len(twice)):.4f} per question\n")

    for name, label in (("rule_right", "rule"), ("score_right", "best score")):
        _print_interval(label, accuracy_interval(right(name), over_laws=True))
    _print_interval("model, for these ten laws only", accuracy_interval(right("right")))
    interval = accuracy_interval(right("right"), over_laws=True)
    _print_interval("model, which decides", interval)
    return above_zero(interval)


def _print_interval(label: str, interval: Interval) -> None:
    mean, low, high = interval
    print(f"{label}: accuracy {mean + CHANCE:.1%}, minus chance {mean:+.3f} "
          f"(95% interval {low:+.3f} to {high:+.3f})")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m physlaw.pilot", description=__doc__)
    parser.add_argument("--seeds", type=int, nargs="+", required=True)
    parser.add_argument("--budget", type=int, default=100_000, help="evaluations per run")
    parser.add_argument("--jobs", type=int, default=4, help="parallel processes for the runs")
    parser.add_argument("--cap", type=float, required=True, help="most dollars to spend")
    parser.add_argument("--record", required=True, help="every call; an existing one is resumed")
    parser.add_argument("--log", required=True, help="write the result here, as JSON lines")
    parser.add_argument("--dry-run", action="store_true", help="show one question, send nothing")
    args = parser.parse_args(argv)
    if args.jobs < 1 or args.budget < 1 or min(args.seeds) < 0:
        parser.error("--jobs and --budget must be at least 1, and seeds cannot be negative")
    if os.path.exists(args.log):
        parser.error(f"{args.log} already exists; choose another name")
    try:
        advisor = Advisor(LLMConfig(), Path(args.record), args.cap)
    except ValueError as err:
        parser.error(str(err))

    cases = list(product(BALANCED_DEV, dict.fromkeys(args.seeds), NOISE_LEVELS))
    with ProcessPoolExecutor(args.jobs) as pool:
        done = pool.map(snapshots, *zip(*cases), [args.budget] * len(cases))
        taken = [s for group in done for s in group]
    again = repeats(len(taken))
    if args.dry_run:
        distinct = len({question(s.evidence) for s in taken})
        print(f"{len(taken)} questions, {distinct} different, {len(again)} asked twice\n")
        print(f"SYSTEM\n{SYSTEM}\n\nFIRST QUESTION\n{question(taken[0].evidence)}")
        return 0

    questions = [(i, 0) for i in range(len(taken))] + [(i, 1) for i in again]
    answers = {}
    pool = ThreadPoolExecutor(CALLS)
    try:
        asked = {q: pool.submit(advisor.ask, taken[q[0]].evidence, q[1]) for q in questions}
        for q, future in asked.items():
            answers[q] = future.result().tolist()
    except Exception as err:
        # Only the type: the message of an API error is not needed, and a cap explains itself.
        reason = str(err) if type(err).__module__.startswith("physlaw") else type(err).__name__
        if not_signed_in(err):
            reason += ": you need to sign in first, nothing was sent"
        print(f"stopped: {reason}\nEvery answer so far is kept in {args.record}. "
              "Run the same command again to go on.", file=sys.stderr)
        return 2
    finally:
        pool.shutdown(cancel_futures=True)

    rows = []
    for i, s in enumerate(taken):
        family = BALANCED_DEV[s.law]
        correct = FAMILIES.index(family)
        rule = rule_advice(s.evidence).tolist()
        score = [-1.0 if f is None else f for f in s.fitness]
        rows.append({
            **asdict(s), "family": family, "advice": answers[i, 0], "again": answers.get((i, 1)),
            "rule": rule, "right": accuracy(answers[i, 0], correct),
            "rule_right": accuracy(rule, correct), "score_right": accuracy(score, correct),
        })
    with open(args.log, "x") as out:
        for row in rows:
            print(json.dumps(row, allow_nan=False), file=out)
    passed = _report(rows, advisor)
    print("PASS" if passed else "FAIL")
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
