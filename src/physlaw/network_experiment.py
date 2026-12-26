"""Does a neural network between the data and the search give better equations?

Runs the same search on the raw data and on the predictions of a network, and compares both
equations with the true function on 1,000 fixed points. Plan: docs/network-experiment-plan.md.
"""

import argparse
import csv
import os
import sys
from dataclasses import asdict, replace
from itertools import product
from pathlib import Path
from time import perf_counter

import numpy as np

from physlaw import plots, runlog
from physlaw.expr import evaluate, to_text
from physlaw.function_error import measure, points
from physlaw.gate import judge
from physlaw.network import NetworkConfig, train
from physlaw.phase2 import Interval, general_interval, paired_interval
from physlaw.phase3 import NOISE_LEVELS
from physlaw.phase4 import TUNED, Row, data_for, make_portfolio
from physlaw.tasks import BALANCED_DEV, BALANCED_TEST, LAWS, X_HIGH, Data, Split

PIPELINES = ("original", "network")
EXACT = 1e-6  # largest error of an exact match, as a share of the output range
# Errors enter the verdict as powers of ten of the output range, inside these limits. Below the
# lowest, digits no longer matter. An equation without a value counts as the highest.
LOWEST, HIGHEST = -6.0, 3.0


def generated(data: Data, seed: int, config: NetworkConfig) -> tuple[Data, dict[str, float]]:
    """The data with the training points replaced by as many predictions, inside their range."""
    began = perf_counter()
    predict = train(data.train, data.validation, np.random.default_rng([seed, 5]), config)
    trained = perf_counter()
    x = np.linspace(data.train.x.min(), data.train.x.max(), len(data.train.x))
    y = predict(x)
    costs = {"training_seconds": trained - began, "prediction_seconds": perf_counter() - trained}
    return replace(data, train=Split(x, y)), costs


def run_pair(
    law: str, seed: int, noise: float, budget: int, config: NetworkConfig, final: bool = False
) -> tuple[list[Row], dict[str, np.ndarray]]:
    """Both pipelines on the same data: their rows, and their values on the 1,000 points."""
    data = data_for(law, seed, noise, final)
    x = points()
    truth = evaluate(LAWS[law].expr, x)
    table, rows = {"x": x, "truth": truth}, []
    for name in PIPELINES:
        try:
            row, values = _run_one(name, law, seed, noise, budget, config, data)
        except Exception as err:
            row, values = _failed(name, law, seed, noise, budget, err), np.full(len(x), np.nan)
        rows.append(row)
        table[name] = values
    for name in PIPELINES:
        with np.errstate(all="ignore"):
            table[f"error_{name}"] = np.abs(table[name] - truth)
    return rows, table


def _run_one(name, law, seed, noise, budget, config, data) -> tuple[Row, np.ndarray]:
    costs = {"training_seconds": 0.0, "prediction_seconds": 0.0}
    if name == "network":
        data, costs = generated(data, seed, config)
    portfolio = make_portfolio("softmax", data, seed, budget, TUNED["softmax"])
    began = perf_counter()
    portfolio.run()
    costs["search_seconds"] = perf_counter() - began
    costs["total_seconds"] = sum(costs.values())
    costs["evaluations"] = portfolio.counter.spent
    result = asdict(judge(law, seed, portfolio.best, portfolio.history, data))
    best = portfolio.best.expr if portfolio.best else None
    row = _row(name, law, seed, noise, budget, best, result["recovered"]) | result
    values = evaluate(best, points()) if best else np.full(len(points()), np.nan)
    return row | {"costs": costs, "size": best.size if best else None, "failed": None}, values


def _row(name, law, seed, noise, budget, best, recovered) -> Row:
    errors = measure(best, LAWS[law].expr)
    output_range = float(np.ptp(evaluate(LAWS[law].expr, points())))
    return {
        "pipeline": name, "law": law, "seed": seed, "noise": noise, "budget": budget,
        "truth": to_text(LAWS[law].expr), "errors": errors, "output_range": output_range,
        "exact": is_exact(recovered, errors["whole"], output_range),
    }


def is_exact(recovered: bool, whole: dict, output_range: float) -> bool:
    """SymPy finds the same formula, and its constants make no visible difference."""
    return recovered and whole["max_error"] is not None \
        and whole["max_error"] <= EXACT * output_range


def _failed(name, law, seed, noise, budget, err: BaseException) -> Row:
    print(f"{name} {law} seed {seed} noise {noise:g}: {type(err).__name__}: {err}", file=sys.stderr)
    return _row(name, law, seed, noise, budget, None, False) | {
        "recovered": False, "undecided": True, "evals_to_recovery": None, "expression": "",
        "size": None, "costs": None, "failed": type(err).__name__,
    }


def _job(law, seed, noise, budget, config, final, out: str) -> list[Row]:
    rows, table = run_pair(law, seed, noise, budget, config, final)
    with open(_table_path(out, law, seed, noise), "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(table)
        writer.writerows(zip(*(map(repr, map(float, column)) for column in table.values())))
    return rows


def _lost(law, seed, noise, budget, config, final, out, err) -> list[Row]:
    return [_failed(name, law, seed, noise, budget, err) for name in PIPELINES]


def _table_path(out: str, law: str, seed: int, noise: float) -> Path:
    return Path(out) / "predictions" / f"{law}_noise{noise:g}_seed{seed}.csv"


# --- report ---


def verdict(rows: list[Row], noises=NOISE_LEVELS) -> tuple[str, Interval, Interval]:
    """Powers of ten between the errors, network minus original. Below 0 the network is closer."""
    differences = _differences(rows, _log_error, noises)
    interval = paired_interval(differences, np.random.default_rng(0), level=0.95)
    general = general_interval(differences, np.random.default_rng(0))
    if interval[2] < -1e-9:
        return "the network helps", interval, general
    if interval[1] > 1e-9:
        return "the network hurts", interval, general
    return "inconclusive", interval, general


def _log_error(row: Row) -> float:
    rmse = row["errors"]["whole"]["rmse"]
    if rmse is None:
        return HIGHEST
    return float(np.clip(np.log10(max(rmse / row["output_range"], 1e-300)), LOWEST, HIGHEST))


def _differences(rows: list[Row], value, noises) -> dict[str, list[float]]:
    found = {(r["pipeline"], r["law"], r["seed"], r["noise"]): value(r) for r in rows}
    return {
        law: [
            float(np.mean([found["network", law, s, n] - found["original", law, s, n]
                           for n in noises]))
            for s in dict.fromkeys(r["seed"] for r in rows)
        ]
        for law in dict.fromkeys(r["law"] for r in rows)
    }


def _middle(rows: list[Row], *path: str) -> float | None:
    """Median. A run without a value is worse than any other, so it can make this None."""
    values = []
    for r in rows:
        for key in path:
            r = r[key] if r is not None else None
        values.append(np.inf if r is None else r)
    middle = float(np.median(values))
    return middle if np.isfinite(middle) else None


def _show(value: float | None, digits: int = 3) -> str:
    return "none" if value is None else f"{value:.{digits}g}"


def _summary(rows: list[Row], final: bool) -> str:
    out = ["test laws" if final else "development laws: decides nothing", ""]
    out.append(f"{'medians over all laws':<24}" + "".join(f"{p:>12}" for p in PIPELINES))
    mine = {p: [r for r in rows if r["pipeline"] == p] for p in PIPELINES}
    for label, path in (
        ("accuracy %", ("errors", "whole", "accuracy")),
        ("accuracy %, inside data", ("errors", "inside", "accuracy")),
        ("accuracy %, beyond data", ("errors", "beyond", "accuracy")),
        ("training seconds", ("costs", "training_seconds")),
        ("prediction seconds", ("costs", "prediction_seconds")),
        ("search seconds", ("costs", "search_seconds")),
        ("total seconds", ("costs", "total_seconds")),
        ("evaluations", ("costs", "evaluations")),
    ):
        out.append(f"{label:<24}" + "".join(
            f"{_show(_middle(mine[p], *path), 6 if label == 'evaluations' else 3):>12}"
            for p in PIPELINES))
    counts = {
        "exact matches": lambda r: r["exact"],
        "recovered (1% rule)": lambda r: r["recovered"],
        "no value somewhere": lambda r: r["errors"]["whole"]["invalid_points"] > 0,
        "undecided or failed": lambda r: r["undecided"],
    }
    for label, test in counts.items():
        out.append(f"{label:<24}" + "".join(f"{sum(map(test, mine[p])):>12}" for p in PIPELINES))
    out.append(f"runs per pipeline: {len(mine['original'])}")

    recovery = paired_interval(
        _differences(rows, lambda r: float(r["recovered"]), NOISE_LEVELS),
        np.random.default_rng(0), level=0.95)
    out += ["", "for information",
            f"  recovery, network - original = {_interval(recovery)}"]
    for noise in NOISE_LEVELS:
        out.append(f"  noise {noise:g}: log10 error ratio {_interval(verdict(rows, (noise,))[1])}")
    word, interval, general = verdict(rows)
    holds = (interval[1] > 0 and general[1] > 0) or (interval[2] < 0 and general[2] < 0)
    out += ["", "VERDICT",
            f"log10(RMSE network / RMSE original) = {_interval(interval)}: {word}",
            f"  with laws resampled too {general[1]:+.3f} to {general[2]:+.3f}: "
            + ("holds for other laws of this kind" if holds else "no claim beyond these laws")]
    return "\n".join(out)


def _interval(i: Interval) -> str:
    return f"{i[0]:+.3f} (95% interval {i[1]:+.3f} to {i[2]:+.3f})"


def _report(out: str, plan: dict) -> None:
    rows = runlog.finished(str(Path(out) / "log.jsonl"), _keys(plan))
    summary = _summary(rows, plan["final"])
    first = plan["seeds"][0]
    text = [
        "# Network-assisted symbolic regression: results", "", "```", summary, "```", "",
        "**Accuracy %** is 100 · max(0, 1 − MAE / output range). A flat line at the mean already "
        "gets about 75%, so read it with MAE and RMSE. **Exact** means the same formula, with "
        "constants that make no visible difference. **Recovered** allows constants within 1%.",
        "", f"Errors are medians over {len(plan['seeds'])} seeds. Equations and plots show seed "
        f"{first}, the first one, always. All others are in `log.jsonl` and `predictions/`.",
        "", "![All laws](plots/all_laws.svg)", "",
    ]
    for law in plan["laws"]:
        text += _law_section(out, rows, law, first)
    _save(out, "all_laws", _overview(rows, plan["laws"]))
    (Path(out) / "report.md").write_text("\n".join(text), encoding="utf-8")
    print(summary)


def _law_section(out: str, rows: list[Row], law: str, first: int) -> list[str]:
    text = [f"## {law}", "", f"True function: `{to_text(LAWS[law].expr)}`", ""]
    for noise in NOISE_LEVELS:
        name = f"{law}_noise{noise:g}"
        text += [f"### Noise {noise:g}", "",
                 "| Pipeline | MAE | RMSE | Max error | Relative error | Accuracy % | Exact "
                 "| Recovered | Seconds | Evaluations |", "|---|---|---|---|---|---|---|---|---|---|"]
        equations = []
        for p in PIPELINES:
            mine = [r for r in rows if (r["pipeline"], r["law"], r["noise"]) == (p, law, noise)]
            cells = [_show(_middle(mine, "errors", "whole", m))
                     for m in ("mae", "rmse", "max_error", "relative_error", "accuracy")]
            n = len(mine)
            cells += [f"{sum(r['exact'] for r in mine)}/{n}", f"{sum(r['recovered'] for r in mine)}/{n}",
                      _show(_middle(mine, "costs", "total_seconds")),
                      _show(_middle(mine, "costs", "evaluations"), 6)]
            text.append(f"| {p} | " + " | ".join(cells) + " |")
            shown = next(r for r in mine if r["seed"] == first)
            equations.append(f"- {p}: `{shown['expression'] or 'none'}`")
        text += ["", *equations, "",
                 f"![Functions](plots/{name}_functions.svg)", f"![Errors](plots/{name}_errors.svg)", ""]
        _law_plots(out, law, noise, first, name)
    return text


def _law_plots(out: str, law: str, noise: float, seed: int, name: str) -> None:
    path = _table_path(out, law, seed, noise)
    if path.exists():
        with open(path) as f:
            head, *body = csv.reader(f)
        t = dict(zip(head, np.array(body, dtype=float).T))
    else:  # the process died before it could save anything
        t = {"x": points(), "truth": evaluate(LAWS[law].expr, points())} | {
            k: np.full(len(points()), np.nan)
            for k in (*PIPELINES, *(f"error_{p}" for p in PIPELINES))}
    low, high = t["truth"].min(), t["truth"].max()
    around = (low - 0.5 * (high - low), high + 0.5 * (high - low))  # an equation may explode
    title, mark = f"{law}, noise {noise:g}, seed {seed}", (X_HIGH, "end of the data")
    colors = dict(zip(PIPELINES, (plots.ORIGINAL, plots.NETWORK)))
    _save(out, f"{name}_functions", plots.lines(
        title, t["x"], [("true function", t["truth"], plots.TRUTH, 7),
                        *((p, t[p], colors[p], 2) for p in PIPELINES)],
        "y", limits=around, mark=mark))
    _save(out, f"{name}_errors", plots.lines(
        f"{title}: absolute error", t["x"],
        [(p, t[f"error_{p}"], colors[p], 2) for p in PIPELINES], "|error|, log scale",
        log=True, mark=mark))


def _overview(rows: list[Row], laws: list[str]) -> str:
    def series(field: str):
        return [
            (p, [_middle([r for r in rows if r["pipeline"] == p and r["law"] == law],
                         "errors", "whole", field) for law in laws], color)
            for p, color in zip(PIPELINES, (plots.ORIGINAL, plots.NETWORK))
        ]

    return plots.dots("Median error per law, all seeds and noise levels", laws,
                      [("MAE", series("mae")), ("RMSE", series("rmse"))])


def _save(out: str, name: str, svg: str) -> None:
    (Path(out) / "plots" / f"{name}.svg").write_text(svg, encoding="utf-8")


def _keys(plan: dict) -> list[list]:
    return [list(k) for k in product(plan["laws"], plan["seeds"], plan["noise"])]


def main(argv: list[str] | None = None) -> int:
    default = NetworkConfig()
    parser = argparse.ArgumentParser(
        prog="python -m physlaw.network_experiment", description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("run", help="run both pipelines; continues an unfinished folder")
    run.add_argument("--seeds", type=int, nargs="+", required=True)
    run.add_argument("--budget", type=int, default=100_000, help="evaluations per search")
    run.add_argument("--jobs", type=int, default=4, help="parallel processes")
    run.add_argument("--hidden", type=int, nargs="+", default=list(default.hidden),
                     help="units of each hidden layer")
    run.add_argument("--starts", type=int, default=default.starts, help="networks to average")
    run.add_argument("--steps", type=int, default=default.max_steps, help="most training steps")
    run.add_argument("--final", action="store_true", help="use the test laws, done once")
    again = commands.add_parser("report", help="write the report and the plots again")
    for p in (run, again):
        p.add_argument("--out", required=True, help="folder for the log, predictions and plots")
    args = parser.parse_args(argv)
    log = str(Path(args.out) / "log.jsonl")

    if args.command == "report":
        try:
            _report(args.out, runlog.plan_of(log))
        except ValueError as err:
            print(err, file=sys.stderr)
            return 2
        return 0

    if args.jobs < 1 or args.budget < 1 or min(args.seeds) < 0:
        parser.error("--jobs and --budget must be at least 1, and seeds cannot be negative")
    try:
        config = NetworkConfig(tuple(args.hidden), args.starts, args.steps)
        plan = {
            "experiment": "network", "laws": list(BALANCED_TEST if args.final else BALANCED_DEV),
            "seeds": list(dict.fromkeys(args.seeds)), "noise": list(NOISE_LEVELS),
            "budget": args.budget, "network": asdict(config), "final": args.final,
        }
        for folder in ("predictions", "plots"):
            os.makedirs(Path(args.out) / folder, exist_ok=True)
        runlog.start(log, plan)
    except ValueError as err:
        parser.error(str(err))
    jobs = [(key, (*key, args.budget, config, args.final, args.out)) for key in _keys(plan)]
    runlog.run(jobs, _job, _lost, args.jobs, log)
    _report(args.out, plan)
    return 0


if __name__ == "__main__":
    sys.exit(main())
