"""Phase 4: does advice split the budget between hypotheses better than a formula does?"""

import argparse
import json
import os
import sys
from collections import Counter
from collections.abc import Iterable
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass
from itertools import product

import numpy as np

from physlaw.advice import rule_advice
from physlaw.allocator import weights, z_scores
from physlaw.editor import Editor
from physlaw.expr import Node, evaluate
from physlaw.families import FAMILIES
from physlaw.fitness import nmse, y_scale
from physlaw.gate import judge
from physlaw.llm import accuracy
from physlaw.local import ServerError, WrongServer, add_options, connect
from physlaw.phase2 import Interval, general_interval, paired_interval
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
READY_ARMS = tuple(a for a in ARMS if a not in LLM_ARMS)  # the approved final test
DELTA = 0.05
# Only these get a verdict (docs/phase-4-final-test.md).
DECIDING = (("softmax", "uniform_own"), ("rule", "softmax"))
# With LLM arms: the main claim of the design needs a win in all three.
MAIN_CLAIM = (("combined", "softmax"), ("combined", "shuffled"), ("combined", "rule"))
FOR_INFORMATION = (
    ("rule", "uniform_own"),
    ("softmax", "uniform"),
    ("rule", "uniform"),
    ("uniform_own", "uniform"),
    ("llm_only", "softmax"),
    ("llm_only", "uniform_own"),
)
MISLEADING = 0.2  # the best early score is right less often than chance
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


def data_for(law: str, seed: int, noise: float, final: bool) -> Data:
    if law in BALANCED_TEST and not final:
        raise ValueError(f"{law} is a test law: it needs --final")
    return make_data(LAWS[law], np.random.default_rng([seed, 0]), noise)


def make_portfolio(
    arm: str, data: Data, seed: int, budget: int, settings: Settings | None,
    advise: Advise | None = None, edit: Editor | None = None,
) -> Portfolio:
    if arm not in ARMS:
        raise ValueError(f"unknown arm {arm!r}")
    if arm not in EQUAL_ARMS and settings is None:
        raise ValueError(f"{arm} needs settings")
    return Portfolio(
        data,
        budget,
        seed,
        _allocation(arm, settings),
        own_operators=arm != "uniform",
        advise=_advisor(arm, seed, advise),
        edit=edit,
    )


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
    data = data_for(law, seed, noise, final)
    portfolio = make_portfolio(arm, data, seed, budget, settings, advise)
    portfolio.run()
    best = portfolio.best.expr if portfolio.best else None
    return {
        "arm": arm,
        "settings": asdict(settings) if settings else None,
        "noise": noise,
        "budget": budget,
        **asdict(judge(law, seed, portfolio.best, portfolio.history, data)),
        **errors(best, data),
        "rounds": [asdict(r) for r in portfolio.log],
    }


def errors(best: Node | None, data: Data) -> Row:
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


def _run_safely(
    arm: str, law: str, seed: int, noise: float, budget: int,
    settings: Settings | None = None, *rest: object,
) -> Row:
    """An error in one run must not end hours of others: it gives a row without a result."""
    try:
        return run_arm(arm, law, seed, noise, budget, settings, *rest) | {"failed": None}
    except ServerError:
        raise  # an outage of the model is not a result
    except Exception as err:
        print(f"{arm} {law} seed {seed} noise {noise:g}: {type(err).__name__}: {err}",
              file=sys.stderr)
        return {
            "arm": arm, "settings": asdict(settings) if settings else None, "noise": noise,
            "budget": budget, "law": law, "seed": seed, "recovered": False,
            "evals_to_recovery": None, "expression": "", "undecided": True, "size": None,
            "test_error": None, "extrapolation_error": None, "rounds": [],
            "failed": type(err).__name__,
        }


def _run_all(jobs: list[tuple], processes: int, log: str) -> list[Row]:
    rows = []
    with open(log, "x") as out, ProcessPoolExecutor(processes) as pool:
        for row in pool.map(_run_safely, *zip(*jobs)):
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


def print_recovered(rows: list[Row], arms: list[str], laws: list[str]) -> None:
    for noise in NOISE_LEVELS:
        print(f"\nnoise {noise:g}: recovered runs")
        print(f"{'law':<22}", *(f"{a:>12}" for a in arms))
        for law in laws:
            counts = (
                sum(r["recovered"] for r in rows
                    if (r["arm"], r["law"], r["noise"]) == (a, law, noise))
                for a in arms
            )
            print(f"{law:<22}", *(f"{c:>12}" for c in counts))


def _report_final(rows: list[Row], arms: list[str], laws: list[str], final: bool) -> None:
    print("final test" if final else "rehearsal on development laws: decides nothing")
    print_recovered(rows, arms, [*laws, REPORTED] if final else laws)
    families = {law: (BALANCED_DEV | BALANCED_TEST)[law] for law in laws}
    pooled = [r for r in rows if r["law"] in families]
    print("\nby family, both noise levels: recovered runs")
    for family in FAMILIES:
        counts = (
            sum(r["recovered"] for r in pooled
                if r["arm"] == a and families[r["law"]] == family)
            for a in arms
        )
        print(f"{family:<22}", *(f"{c:>12}" for c in counts))

    print(f"\n{'medians':<12}{'own budget':>12}{'evaluations':>13}{'test error':>12}"
          f"{'beyond x':>12}{'size':>6}")
    for arm in arms:
        mine = [r for r in pooled if r["arm"] == arm]
        reached = [r["evals_to_recovery"] for r in mine if r["recovered"]]
        print(f"{arm:<12}{own_share(rows, arm, families):>12.1%}{median(reached):>13}"
              f"{median([r['test_error'] for r in mine], 3):>12}"
              f"{median([r['extrapolation_error'] for r in mine], 3):>12}"
              f"{median([r['size'] for r in mine]):>6}")
    print("evaluations: recovered runs only")

    def both(pair: tuple[str, str]) -> bool:
        return pair[0] in arms and pair[1] in arms

    if "uniform_own" in arms:
        hard = misleading(rows, families)
        rest = [law for law in laws if law not in hard]
        print(f"\nlaws with misleading early scores ({len(hard)}): {', '.join(hard) or 'none'}")
        for label, group in (("misleading laws", hard), ("other laws", rest)):
            if not group:
                print(f"  {label}: none")
                continue
            for pair in filter(both, DECIDING):
                print(f"  {label}: {compared(pair, interval_of(rows, pair, group))}")

    print("\nfor information")
    claim_arms = dict.fromkeys(a for pair in MAIN_CLAIM for a in pair)
    missing = [a for a in claim_arms if a not in arms] if "combined" in arms else []
    for pair in filter(both, FOR_INFORMATION + (MAIN_CLAIM if missing else ())):
        print(f"  {compared(pair, interval_of(rows, pair, laws))}")

    print(f"\nruns {len(rows)}: {troubles(pooled)}")
    if len(pooled) < len(rows):
        print(f"{REPORTED}: {troubles([r for r in rows if r['law'] == REPORTED])}")
    print("\nDECIDES")
    for pair in filter(both, DECIDING):
        decide(pooled, pair, laws)
    if missing:
        print(f"main claim: needs {', '.join(missing)} too")
    if all(map(both, MAIN_CLAIM)):
        won = [decide(pooled, pair, laws).startswith("win") for pair in MAIN_CLAIM]
        print(f"main claim: {'holds on these laws' if all(won) else 'not shown'}")


def decide(rows: list[Row], pair: tuple[str, str], laws: list[str]) -> str:
    """Prints and returns the verdict. Undecided runs must not be able to change it."""
    cases = _cases(rows, pair)
    intervals = [interval_of(c, pair, laws) for c in cases]
    wide = [
        general_interval(differences(c, *pair, laws), np.random.default_rng(0)) for c in cases
    ]
    verdicts = {verdict(i) for i in intervals}
    settled = verdicts.pop() if len(verdicts) == 1 else "inconclusive"
    general = all(map(above_zero, intervals + wide))
    claim = "holds for other laws of this kind" if general else "no claim beyond these laws"
    print(f"{compared(pair, intervals[0])}: {settled}")
    print(f"  with laws resampled too {wide[0][1]:+.3f} to {wide[0][2]:+.3f}: {claim}")
    if len(cases) > 1:
        count = sum(r["undecided"] for r in rows if r["arm"] in pair)
        effect = "could change the verdict" if verdicts else "same verdict in every case"
        print(f"  {count} undecided or failed runs: {effect}")
    return settled


def troubles(rows: list[Row]) -> str:
    failed = sum(bool(r.get("failed")) for r in rows)
    return f"undecided {sum(r['undecided'] for r in rows) - failed}, failed {failed}"


def _cases(rows: list[Row], pair: tuple[str, str]) -> list[list[Row]]:
    """Undecided runs as misses, then as bad and as good as possible for the first arm."""
    if not any(r["undecided"] for r in rows if r["arm"] in pair):
        return [rows]

    def filled(good: bool) -> list[Row]:
        return [
            r | {"recovered": good == (r["arm"] == pair[0])}
            if r["undecided"] and r["arm"] in pair else r
            for r in rows
        ]

    return [rows, filled(False), filled(True)]


def interval_of(rows: list[Row], pair: tuple[str, str], laws: Iterable[str]) -> Interval:
    return paired_interval(differences(rows, *pair, laws), np.random.default_rng(0), level=0.95)


def compared(pair: tuple[str, str], interval: Interval) -> str:
    mean, low, high = interval
    return (f"recovery {pair[0]} - {pair[1]} = {mean:+.3f} "
            f"(95% interval {low:+.3f} to {high:+.3f})")


def median(values: list[float | None], digits: int = 6) -> str:
    """A run without a value is worse than any other."""
    middle = np.median([np.inf if v is None else v for v in values]) if values else np.inf
    return f"{middle:.{digits}g}" if np.isfinite(middle) else "-"


def misleading(rows: list[Row], families: dict[str, str]) -> list[str]:
    """Laws whose best score after round 1 of uniform_own is rarely that of the right family."""
    right = {law: [] for law in families}
    for r in rows:
        if r["arm"] == "uniform_own" and r["law"] in families and r["rounds"]:
            scores = [-1.0 if f is None else f for f in r["rounds"][0]["fitness"]]
            right[r["law"]].append(accuracy(scores, FAMILIES.index(families[r["law"]])))
    return [law for law, v in right.items() if v and np.mean(v) < MISLEADING - 1e-9]


def own_share(rows: list[Row], arm: str, families: dict[str, str]) -> float:
    """Share of all evaluations that went to the right family."""
    spent = [
        (r["rounds"][-1]["spent"], FAMILIES.index(families[r["law"]]))
        for r in rows if r["arm"] == arm and r["law"] in families and r["rounds"]
    ]
    return sum(s[own] for s, own in spent) / max(1, sum(sum(s) for s, _ in spent))


def _read_log(log: str, jobs: list[tuple]) -> list[Row] | None:
    """The rows, only if they are exactly these runs, each once."""
    try:
        with open(log) as f:
            rows = [json.loads(line) for line in f]
        found = Counter(
            (r["arm"], r["law"], r["seed"], r["noise"], r["budget"], json.dumps(r["settings"]))
            for r in rows
        )
    except (OSError, ValueError, KeyError, TypeError):
        return None
    wanted = Counter((*j[:5], json.dumps(asdict(j[5]) if j[5] else None)) for j in jobs)
    return rows if found == wanted else None


def settings_of(arm: str) -> Settings | None:
    return TUNED.get("combined" if arm == "shuffled" else arm)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m physlaw.phase4", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    tune = commands.add_parser("tune", help="try six settings of one arm, development laws only")
    tune.add_argument("arm", choices=("softmax", "rule", "llm_only", "combined"))
    tune.add_argument("--tau", type=float, help="the tau chosen for softmax")
    test = commands.add_parser("final", help="compare arms; development laws unless --final")
    test.add_argument("--final", action="store_true", help="use the test laws, which is done once")
    again = commands.add_parser("report", help="print the report of `final` again from its log")
    again.add_argument("--final", action="store_true", help="the log is about the test laws")
    for p in (test, again):
        p.add_argument("--arms", nargs="+", choices=ARMS, default=list(READY_ARMS))
    for p in (tune, test):
        add_options(p)
    for p in (tune, test, again):
        p.add_argument("--seeds", type=int, nargs="+", required=True)
        p.add_argument("--budget", type=int, default=100_000, help="evaluations per run")
        p.add_argument("--jobs", type=int, default=4, help="parallel processes")
        p.add_argument("--log", required=True, help="write every run here, as JSON lines")
    args = parser.parse_args(argv)
    if args.jobs < 1 or args.budget < 1 or min(args.seeds) < 0:
        parser.error("--jobs and --budget must be at least 1, and seeds cannot be negative")
    if args.command != "report" and os.path.exists(args.log):
        parser.error(f"{args.log} already exists; choose another name")
    seeds = list(dict.fromkeys(args.seeds))
    if args.command == "tune":
        if args.arm in ("rule", "combined") and not (args.tau and args.tau > 0):
            parser.error(f"{args.arm} needs --tau above 0")
        arms = [args.arm]
    else:
        arms = [a for a in ARMS if a in args.arms]
        missing = [a for a in arms if a not in EQUAL_ARMS and settings_of(a) is None]
        if missing:
            parser.error(f"not tuned yet: {', '.join(missing)}")

    advise = None
    if args.command != "report" and any(a in LLM_ARMS for a in arms):
        try:
            advise = connect(args)
        except ValueError as err:
            parser.error(str(err))
        except WrongServer as err:
            print(f"stopped: {err}", file=sys.stderr)
            return 2
    try:
        if args.command == "tune":
            settings = grid(args.arm, args.tau)
            jobs = [
                (args.arm, law, seed, noise, args.budget, s, advise)
                for s, law, seed, noise in product(settings, BALANCED_DEV, seeds, NOISE_LEVELS)
            ]
            _report_tuning(_run_all(jobs, args.jobs, args.log), settings)
            return 0

        laws = list(BALANCED_TEST if args.final else BALANCED_DEV)
        jobs = [
            (arm, law, seed, noise, args.budget, settings_of(arm),
             advise if arm in LLM_ARMS else None, args.final)
            for arm, law, seed, noise in product(
                arms, [*laws, REPORTED] if args.final else laws, seeds, NOISE_LEVELS
            )
        ]
        if args.command == "report":
            rows = _read_log(args.log, jobs)
            if rows is None:
                print(f"{args.log} does not match these seeds, arms, laws, budget and settings",
                      file=sys.stderr)
                return 2
        else:
            rows = _run_all(jobs, args.jobs, args.log)
    except ServerError as err:
        print(f"stopped: {err}\nEvery answer so far is kept in {args.record}. Run the command "
              f"again with a new --log to go on.", file=sys.stderr)
        return 2
    _report_final(rows, arms, laws, args.final)
    return 0


if __name__ == "__main__":
    sys.exit(main())
