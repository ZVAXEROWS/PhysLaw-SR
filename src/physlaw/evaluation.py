"""Judges a discovered equation twice: how close its values are, and whether it is the law.

The two answers are kept apart. A close curve is not a discovered law, and an equation that is not
the law can still be a good approximation. See docs/evaluation.md.
"""

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

from physlaw.baselines import MAX_PYSR_TEXT, parse
from physlaw.expr import Node, evaluate
from physlaw.function_error import measure, points
from physlaw.recovery import Undecided, is_recovered, same_structure
from physlaw.tasks import LAWS, X_HIGH, Law, Split

CLOSE, ROUGH = 0.01, 0.2  # largest NRMSE. A flat line at the mean has 1
EXACT = 1e-6  # largest error of an exact match, as a share of the output range
CLOSENESS = ("close", "rough", "poor", "invalid")
RECOVERY = ("exact", "recovered", "structure", "different", "undecided", "none")
FOUND = ("exact", "recovered")


def approximate(found: Node | None, truth: Node) -> dict[str, dict[str, float | int | None]]:
    """The errors of function_error, plus errors that can be compared between laws.

    For each part (whole, inside the range of the data, beyond it):
    nrmse         RMSE / standard deviation of the truth over the whole domain
    r2            1 - nrmse², only for the whole domain; a flat line at the mean has 0
    nmax          largest error / output range
    within_1pct   share of the points closer than 1% of the output range, also within_5pct
    slope_nrmse   like nrmse, for the first derivative: does it move like the law?
    """
    x = points()
    y = evaluate(truth, x)
    predicted = np.full(len(x), np.nan) if found is None else evaluate(found, x)
    spread, width = float(np.std(y)), float(np.ptp(y))
    slope = np.gradient(y, x)
    slope_spread = float(np.sqrt(np.mean(slope**2)))  # not std: a straight line has a slope too
    with np.errstate(all="ignore"):
        error = np.abs(predicted - y)
        slope_error = np.gradient(predicted, x) - slope
    inside = x <= X_HIGH
    parts = {"whole": np.full(len(x), True), "inside": inside, "beyond": ~inside}
    result = measure(found, truth)
    for name, at in parts.items():
        part = result[name]
        part["nrmse"] = None if part["rmse"] is None else part["rmse"] / spread
        part["nmax"] = None if part["max_error"] is None else part["max_error"] / width
        for percent in (1, 5):
            part[f"within_{percent}pct"] = float(np.mean(error[at] <= percent / 100 * width))
        part["slope_nrmse"] = _finite(slope_error[at], slope_spread)
    nrmse = result["whole"]["nrmse"]
    result["whole"]["r2"] = None if nrmse is None else 1 - nrmse**2
    return result


def _finite(error: np.ndarray, scale: float) -> float | None:
    with np.errstate(all="ignore"):
        value = float(np.sqrt(np.mean(error**2))) / scale
    return value if np.isfinite(value) else None


def closeness(nrmse: float | None) -> str:
    if nrmse is None:
        return "invalid"
    return "close" if nrmse <= CLOSE else "rough" if nrmse <= ROUGH else "poor"


def recovery_level(found: Node | None, law: Law) -> str:
    """exact, recovered (constants within 1%), structure (right formula, wrong constants),
    different, undecided, or none (there is no equation)."""
    if found is None:
        return "none"
    x = points()
    y = evaluate(law.expr, x)
    test = Split(x, y)
    try:
        if is_recovered(found, law, test):
            error = np.abs(evaluate(found, x) - y).max()
            return "exact" if error <= EXACT * np.ptp(y) else "recovered"
        return "structure" if same_structure(found, law, test) else "different"
    except Undecided:
        return "undecided"


def assess(found: Node | None, law: Law) -> dict:
    """Both outcomes. `closeness` is for the whole domain, inside and beyond the data."""
    errors = approximate(found, law.expr)
    return {
        "approximation": errors,
        "closeness": closeness(errors["whole"]["nrmse"]),
        "closeness_inside": closeness(errors["inside"]["nrmse"]),
        "recovery": recovery_level(found, law),
    }


def table(rows: list[dict], by: list[str]) -> str:
    """Closeness against recovery, one block per group."""
    out = []
    for group in dict.fromkeys(tuple(r[k] for k in by) for r in rows):
        mine = [r for r in rows if tuple(r[k] for k in by) == group]
        out.append(f"{', '.join(f'{k} {v}' for k, v in zip(by, group)) or 'all'}: {len(mine)} runs")
        out.append(f"  {'':<11}" + "".join(f"{c:>9}" for c in CLOSENESS))
        cells = Counter((r["recovery"], r["closeness"]) for r in mine)
        for level in RECOVERY:
            if any(cells[level, c] for c in CLOSENESS):
                out.append(f"  {level:<11}" + "".join(f"{cells[level, c]:>9}" for c in CLOSENESS))
        n = len(mine)
        law = sum(r["recovery"] in FOUND for r in mine)
        good = [r for r in mine if r["closeness"] == "close"]
        imitations = sum(r["recovery"] not in FOUND for r in good)
        inside = sum(r["closeness_inside"] == "close" for r in mine)
        errors = [r["nrmse"] if r["nrmse"] is not None else np.inf for r in mine]
        middle = float(np.median(errors))
        out += [f"  the law: {law / n:.1%}   close everywhere: {len(good) / n:.1%}   "
                f"close inside the data: {inside / n:.1%}",
                f"  close but not recovered: {imitations / n:.1%}   median NRMSE "
                + (f"{middle:.3g}" if np.isfinite(middle) else "none"), ""]
    return "\n".join(out)


def _rows(path: Path) -> list[dict]:
    """The rows of a log, with or without a plan in its first line."""
    with open(path) as f:
        lines = [json.loads(line) for line in f]
    rows = [r for line in lines for r in (line["rows"] if "rows" in line else [line])]
    return [r for r in rows if "law" in r]


def _again(row: dict) -> dict:
    text = row.get("equation") or row["expression"]
    result = assess(parse(text, MAX_PYSR_TEXT) if text else None, LAWS[row["law"]])
    names = ("arm", "split", "pipeline", "law", "seed", "noise")
    errors = result.pop("approximation")
    return {k: row[k] for k in names if k in row} | result | {
        "nrmse": errors["whole"]["nrmse"], "nrmse_inside": errors["inside"]["nrmse"],
        "nrmse_beyond": errors["beyond"]["nrmse"], "nmax": errors["whole"]["nmax"],
        "slope_nrmse": errors["whole"]["slope_nrmse"], "was_recovered": row["recovered"],
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m physlaw.evaluation",
        description="Judge the equations in an old log again. The log is only read.")
    parser.add_argument("log", type=Path)
    parser.add_argument("--by", nargs="+", default=[], help="columns to group by, such as arm noise")
    parser.add_argument("--out", type=Path, required=True, help="new file, one line per run")
    parser.add_argument("--jobs", type=int, default=1)
    args = parser.parse_args(argv)
    if args.out.exists():
        parser.error(f"{args.out} already exists; choose another name")
    rows = _rows(args.log)
    if missing := [k for k in args.by if k not in rows[0]]:
        parser.error(f"the log has no column {missing[0]}")
    if args.jobs > 1:
        from concurrent.futures import ProcessPoolExecutor

        with ProcessPoolExecutor(args.jobs) as pool:
            results = list(pool.map(_again, rows, chunksize=20))
    else:
        results = [_again(r) for r in rows]
    with open(args.out, "x") as f:
        for r in results:
            print(json.dumps(r, allow_nan=False), file=f)
    print(table(results, args.by))
    changed = sum((r["recovery"] in FOUND) != r["was_recovered"] for r in results)
    print(f"judged differently than in the log: {changed} of {len(results)} "
          "(rounded constants, or other test points)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
