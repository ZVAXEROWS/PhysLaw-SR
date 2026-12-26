"""Phase 5: is the structural editor worth it, and how do other methods do on the same data?"""

import argparse
import importlib.util
import json
import os
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from itertools import product
from time import perf_counter

import numpy as np

from physlaw import baselines
from physlaw.baselines import Found, FormulaAdvisor, FormulaConfig
from physlaw.editor import EditAdvisor, EditConfig, random_editor
from physlaw.gate import judge
from physlaw.llm import Advisor
from physlaw.local import ServerError, WrongServer, add_options, connect
from physlaw.phase3 import NOISE_LEVELS
from physlaw.phase4 import (
    TUNED,
    Row,
    compared,
    data_for,
    decide,
    errors,
    interval_of,
    make_portfolio,
    median,
    print_recovered,
    troubles,
)
from physlaw.portfolio import Portfolio
from physlaw.tasks import BALANCED_DEV, BALANCED_TEST, Data

EDITORS = ("off", "random", "llm")
METHODS = ("physlaw", "pysr", "pysr_time", "llmsr", "physlaw_few")
NEEDS = {"pysr_time": "physlaw", "physlaw_few": "llmsr"}  # its limit comes from the other one
# The editor claim needs both: more than no editor, and more than random edits.
DECIDING = {
    "edit": (("llm", "off"), ("llm", "random")),
    "compare": (("physlaw", "pysr"), ("physlaw", "pysr_time"), ("physlaw_few", "llmsr")),
}
FOR_INFORMATION = {"edit": (("random", "off"),), "compare": (("physlaw", "llmsr"),)}


class Metered:
    """Counts the tokens of one run, also for answers that were already in the record."""

    def __init__(self, advisor: Advisor):
        self._advisor = advisor
        self.used = [0, 0]

    def __call__(self, e, repeat: int = 0):
        answer = self._advisor.ask(e, repeat)
        for i, n in enumerate(self._advisor.tokens(e, repeat)):
            self.used[i] += n
        return answer


def run_edit(
    editor: str, law: str, seed: int, noise: float, budget: int,
    advisor: EditAdvisor | None = None, final: bool = False,
) -> Row:
    data, meter, edit = data_for(law, seed, noise, final), None, None
    if editor == "random":
        edit = random_editor(np.random.default_rng([seed, 3]))
    elif editor == "llm":
        edit = meter = Metered(advisor)
    portfolio, seconds = _softmax(data, seed, budget, edit)
    row = _row("edit", editor, law, seed, noise, budget, data, portfolio.best, portfolio.history)
    return row | _cost(portfolio.counter.spent, None if meter else seconds, meter) | {
        "rounds": [asdict(r) for r in portfolio.log], "edits": [asdict(e) for e in portfolio.edits],
    }


def run_compare(
    methods: tuple[str, ...], law: str, seed: int, noise: float, budget: int,
    answers: int = 100, advisor: FormulaAdvisor | None = None, final: bool = False,
) -> list[Row]:
    """All methods on the same data. An error in one leaves the others."""
    data = data_for(law, seed, noise, final)
    rows: dict[str, Row] = {}

    def limit(method: str, field: str):
        value = rows[NEEDS[method]].get(field)
        if value is None:
            raise RuntimeError(f"{NEEDS[method]} gave no {field}")
        return value

    def run(method: str) -> Row:
        meter, history = None, None
        if method in ("physlaw", "physlaw_few"):
            most = budget if method == "physlaw" else limit(method, "evaluations")
            p, seconds = _softmax(data, seed, most)
            found, history = Found(p.best, p.counter.spent, seconds), p.history
        elif method == "llmsr":
            meter = Metered(advisor)
            found = baselines.llmsr(data, budget, answers, seed, meter)
        elif method == "pysr":
            found = baselines.pysr(data, seed, evaluations=budget)
        else:
            found = baselines.pysr(data, seed, seconds=limit(method, "seconds"))
        row = _row("compare", method, law, seed, noise, budget, data, found.best, history)
        return row | _cost(found.evaluations, None if meter else found.seconds, meter)

    for method in with_needs(methods):
        try:
            rows[method] = run(method)
        except ServerError:
            raise  # an outage of the model is not a result
        except Exception as err:
            rows[method] = _failed("compare", method, law, seed, noise, budget, err)
    return list(rows.values())


def with_needs(methods: tuple[str, ...]) -> list[str]:
    wanted = {*methods, *(NEEDS[m] for m in methods if m in NEEDS)}
    return [m for m in METHODS if m in wanted]


def _softmax(data: Data, seed: int, budget: int, edit=None) -> tuple[Portfolio, float]:
    """The arm without a model: only an arm that won its test may stand for PhysLaw-SR."""
    p = make_portfolio("softmax", data, seed, budget, TUNED["softmax"], edit=edit)
    began = perf_counter()
    p.run()
    return p, perf_counter() - began


def _row(experiment, arm, law, seed, noise, budget, data, best, history) -> Row:
    """Without a history, nobody knows when the law first led."""
    result = asdict(judge(law, seed, best, history or [(0, best)], data))
    if history is None:
        result["evals_to_recovery"] = None
    return {
        "experiment": experiment, "arm": arm, "noise": noise, "budget": budget, **result,
        **errors(best.expr if best else None, data), "failed": None,
    }


def _cost(evaluations: int | None, seconds: float | None, meter: Metered | None) -> Row:
    """No seconds with a model: answers from the record take no time."""
    tokens = meter.used if meter else (0, 0)
    return {"evaluations": evaluations, "seconds": seconds,
            "input_tokens": tokens[0], "output_tokens": tokens[1]}


def _failed(experiment, arm, law, seed, noise, budget, err: Exception) -> Row:
    print(f"{arm} {law} seed {seed} noise {noise:g}: {type(err).__name__}: {err}", file=sys.stderr)
    return {
        "experiment": experiment, "arm": arm, "noise": noise, "budget": budget, "law": law,
        "seed": seed, "recovered": False, "evals_to_recovery": None, "expression": "",
        "undecided": True, "size": None, "test_error": None, "extrapolation_error": None,
        "failed": type(err).__name__, **_cost(None, None, None),
    }


def _job(experiment: str, what, law: str, seed: int, noise: float, budget: int, *rest) -> list[Row]:
    if experiment == "compare":
        return run_compare(what, law, seed, noise, budget, *rest)
    try:
        return [run_edit(what, law, seed, noise, budget, *rest)]
    except ServerError:
        raise
    except Exception as err:
        return [_failed(experiment, what, law, seed, noise, budget, err)]


def _run_all(jobs: list[tuple], processes: int, log: str) -> list[Row]:
    rows = []
    with open(log, "x") as out, ProcessPoolExecutor(processes) as pool:
        for found in pool.map(_job, *zip(*jobs)):
            rows.extend(found)
            for row in found:
                print(json.dumps(row, allow_nan=False), file=out, flush=True)
    return rows


def _read_log(log: str) -> list[Row] | None:
    """The rows of a finished experiment: every run once, and none missing."""
    try:
        with open(log) as f:
            rows = [json.loads(line) for line in f]
        runs = Counter((r["arm"], r["law"], r["seed"], r["noise"]) for r in rows)
        one = {(r["experiment"], r["budget"]) for r in rows}
    except (OSError, ValueError, KeyError, TypeError):
        return None
    full = product(*({run[i] for run in runs} for i in range(4)))
    return rows if len(one) == 1 and runs == Counter(full) else None


def _report(rows: list[Row]) -> None:
    experiment = rows[0]["experiment"]
    known = EDITORS if experiment == "edit" else METHODS
    arms = [a for a in known if any(r["arm"] == a for r in rows)]
    laws = list(dict.fromkeys(r["law"] for r in rows))
    print("test laws" if set(laws) & set(BALANCED_TEST) else "development laws: decides nothing")
    print_recovered(rows, arms, laws)

    print(f"\n{'medians':<12}{'evaluations':>12}{'seconds':>9}{'tokens in':>11}{'out':>8}"
          f"{'test error':>12}{'beyond x':>12}{'size':>6}")
    for arm in arms:
        mine = [r for r in rows if r["arm"] == arm]

        def middle(field: str, digits: int = 3) -> str:
            return median([r[field] for r in mine], digits)

        print(f"{arm:<12}{middle('evaluations', 6):>12}{middle('seconds'):>9}"
              f"{middle('input_tokens', 6):>11}{middle('output_tokens', 6):>8}"
              f"{middle('test_error'):>12}{middle('extrapolation_error'):>12}{middle('size'):>6}")
    if experiment == "edit":
        for arm in arms:
            outcomes = Counter(e["outcome"] for r in rows if r["arm"] == arm
                               for e in r.get("edits", ()))
            if outcomes:
                print(f"edits, {arm}: " + ", ".join(f"{k} {n}" for k, n in outcomes.most_common()))

    def both(pair: tuple[str, str]) -> bool:
        return pair[0] in arms and pair[1] in arms

    print("\nfor information")
    for pair in filter(both, FOR_INFORMATION[experiment]):
        print(f"  {compared(pair, interval_of(rows, pair, laws))}")
    print(f"\nruns {len(rows)}: {troubles(rows)}")
    print("\nDECIDES")
    won = {pair: decide(rows, pair, laws) for pair in filter(both, DECIDING[experiment])}
    if experiment == "edit" and len(won) == 2:
        holds = all(v.startswith("win") for v in won.values())
        print(f"editor claim: {'holds on these laws' if holds else 'not shown'}")


def _has_pysr() -> bool:
    return importlib.util.find_spec("pysr") is not None


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m physlaw.phase5", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    edit = commands.add_parser("edit", help="the search with no, random and chosen edits")
    edit.add_argument("--editors", nargs="+", choices=EDITORS, default=list(EDITORS))
    compare = commands.add_parser("compare", help="PhysLaw-SR against other methods")
    compare.add_argument("--methods", nargs="+", choices=METHODS, default=list(METHODS))
    compare.add_argument("--answers", type=int, default=100, help="most model answers per run")
    for p in (edit, compare):
        add_options(p)
        p.add_argument("--seeds", type=int, nargs="+", required=True)
        p.add_argument("--budget", type=int, default=100_000, help="evaluations per run")
        p.add_argument("--jobs", type=int, default=4, help="parallel processes")
        p.add_argument("--final", action="store_true", help="use the test laws, done once")
    again = commands.add_parser("report", help="print the report again from a log")
    for p in (edit, compare, again):
        p.add_argument("--log", required=True, help="every run, as JSON lines")
    args = parser.parse_args(argv)

    if args.command == "report":
        rows = _read_log(args.log)
        if rows is None:
            print(f"{args.log} is not the log of one finished experiment", file=sys.stderr)
            return 2
        _report(rows)
        return 0

    if args.jobs < 1 or args.budget < 1 or min(args.seeds) < 0:
        parser.error("--jobs and --budget must be at least 1, and seeds cannot be negative")
    if os.path.exists(args.log):
        parser.error(f"{args.log} already exists; choose another name")
    if args.command == "edit":
        whats = [e for e in EDITORS if e in args.editors]
        uses_model, kinds = "llm" in whats, (EditConfig, EditAdvisor)
    else:
        if args.answers < 1:
            parser.error("--answers must be at least 1")
        methods = tuple(with_needs(args.methods))
        if {"pysr", "pysr_time"} & set(methods) and not _has_pysr():
            parser.error("PySR is not installed: uv sync --group baselines")
        whats, uses_model, kinds = [methods], "llmsr" in methods, (FormulaConfig, FormulaAdvisor)
    advisor = None
    try:
        if uses_model:
            advisor = connect(args, *kinds)
    except ValueError as err:
        parser.error(str(err))
    except WrongServer as err:
        print(f"stopped: {err}", file=sys.stderr)
        return 2

    extra = (args.answers, advisor) if args.command == "compare" else (advisor,)
    jobs = [
        (args.command, what, law, seed, noise, args.budget, *extra, args.final)
        for what, law, seed, noise in product(
            whats, BALANCED_TEST if args.final else BALANCED_DEV,
            dict.fromkeys(args.seeds), NOISE_LEVELS,
        )
    ]
    try:
        rows = _run_all(jobs, args.jobs, args.log)
    except ServerError as err:
        print(f"stopped: {err}\nEvery answer so far is kept in {args.record}. Run the command "
              f"again with a new --log to go on.", file=sys.stderr)
        return 2
    _report(rows)
    return 0


if __name__ == "__main__":
    sys.exit(main())
