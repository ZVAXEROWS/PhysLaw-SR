"""Do second derivatives help? Four separate experiments: docs/second-order-plan.md.

race      B1: Adam, Gauss-Newton and Newton on the same network, same start, same processor time
smooth    B2: a penalty on the network's f'', against no penalty, weight decay and a spline
search    B2: the same search on raw data and on each smoothed version of it
symmetry  B2: even, odd or neither, from f'' or from the values
"""

import argparse
import sys
from dataclasses import asdict, replace
from itertools import product
from pathlib import Path

import numpy as np

from physlaw import curvature as cv
from physlaw import runlog
from physlaw.evaluation import FOUND, assess
from physlaw.gate import judge
from physlaw.network_experiment import write
from physlaw.phase2 import Interval, general_interval, paired_interval
from physlaw.phase4 import TUNED, data_for, make_portfolio
from physlaw.symmetry import SMOOTHERS, SYMMETRY_LAWS, calibrate, sample, share_odd, verdict_of
from physlaw.tasks import BALANCED_DEV, LAWS, Split

Row = dict[str, object]

LOWEST, HIGHEST = -6.0, 3.0  # as in the network experiment: powers of ten of a normalized error
FEWEST_SEEDS = 5
SECONDS = (0.05, 0.2, 1.0)  # processor time per network; the last one decides
RACE_NOISE, SMOOTH_NOISE, SEARCH_NOISE = (0.0, 0.01), (0.01, 0.03, 0.1), (0.01, 0.03)
SMOOTH_ARMS = ("none", "bend", "decay", "spline")
SEARCH_ARMS = ("raw", "none", "bend", "spline")
BUDGET = 100_000


def errors(found: cv.Curve, law: str, train: Split) -> dict[str, float]:
    """log10 of the normalized errors of f, f' and f'' where there are training points."""
    x = np.linspace(train.x.min(), train.x.max(), 200)
    truth = cv.true_curve(LAWS[law].expr, x)
    scales = (np.std(truth[0]), *(np.sqrt(np.mean(t**2)) for t in truth[1:]))
    result = {}
    for name, got, want, scale in zip(("f", "d1", "d2"), found(x), truth, scales):
        with np.errstate(all="ignore"):
            error = float(np.sqrt(np.mean((got - want) ** 2)) / scale)
        error = error if np.isfinite(error) else 10**HIGHEST
        result[name] = float(np.clip(np.log10(max(error, 1e-300)), LOWEST, HIGHEST))
    return result


# --- the work of one job, always the same data and starting weights for every arm ---


def race_job(law: str, seed: int, noise: float) -> list[Row]:
    data, rows = data_for(law, seed, noise, False), []
    for method in cv.METHODS:
        found = cv.race(data.train, data.validation, np.random.default_rng([seed, 6]), method, SECONDS)
        for limit, (curve, loss, steps) in zip(SECONDS, found):
            rows.append({"arm": method, "law": law, "seed": seed, "noise": noise, "seconds": limit,
                         "steps": steps, "training_loss": loss, **errors(curve, law, data.train)})
    return rows


def smoothed(arm: str, train: Split, stop: Split, seed: int) -> tuple[cv.Curve, float | None]:
    rng = np.random.default_rng([seed, 7])
    if arm == "spline":
        return cv.spline(train, stop), None
    if arm == "none":
        return cv.fit(train, stop, rng), 0.0
    return cv.fit_chosen(train, stop, rng, arm)


def smooth_job(law: str, seed: int, noise: float) -> list[Row]:
    data, rows = data_for(law, seed, noise, False), []
    for arm in SMOOTH_ARMS:
        curve, strength = smoothed(arm, data.train, data.validation, seed)
        rows.append({"arm": arm, "law": law, "seed": seed, "noise": noise, "strength": strength,
                     **errors(curve, law, data.train)})
    return rows


def search_job(law: str, seed: int, noise: float, arm: str, budget: int) -> list[Row]:
    data = data_for(law, seed, noise, False)
    if arm != "raw":
        curve, _ = smoothed(arm, data.train, data.validation, seed)
        x = np.linspace(data.train.x.min(), data.train.x.max(), len(data.train.x))
        data = replace(data, train=Split(x, curve(x)[0]))
    portfolio = make_portfolio("softmax", data, seed, budget, TUNED["softmax"])
    portfolio.run()
    best = portfolio.best.expr if portfolio.best else None
    result = asdict(judge(law, seed, portfolio.best, portfolio.history, data))
    return [{"arm": arm, "noise": noise, "budget": budget, **result,
             "equation": write(best) if best else None, **assess(best, LAWS[law])}]


def symmetry_job(law: str, seed: int, noise: float) -> list[Row]:
    train, stop = sample(SYMMETRY_LAWS[law].f, seed, noise)
    return [{"law": law, "seed": seed, "noise": noise, "smoother": s, "detector": d,
             "share": share} for s in SMOOTHERS for d, share in share_odd(s, train, stop, seed).items()]


# --- verdicts ---


def compare(rows: list[Row], a: str, b: str, value, level: float) -> tuple[Interval, Interval]:
    """Mean of value(a) - value(b), paired by law and seed, averaged over the noise levels."""
    found: dict[tuple, list[float]] = {}
    for r in rows:
        found.setdefault((r["arm"], r["law"], r["seed"]), []).append(value(r))
    seeds = list(dict.fromkeys(r["seed"] for r in rows))
    pairs = {law: [float(np.mean(found[a, law, s]) - np.mean(found[b, law, s])) for s in seeds]
             for law in dict.fromkeys(r["law"] for r in rows)}
    return (paired_interval(pairs, np.random.default_rng(0), level),
            general_interval(pairs, np.random.default_rng(0), level))


def word(i: Interval, lower_is_better: bool = True) -> str:
    if i[1] <= 1e-9 and i[2] >= -1e-9:
        return "inconclusive"
    return "better" if (i[2] < 0) == lower_is_better else "worse"


def line(name: str, rows: list[Row], a: str, b: str, value, level: float, lower: bool = True) -> str:
    these, others = compare(rows, a, b, value, level)
    holds = word(others, lower) == word(these, lower) != "inconclusive"
    return (f"{name}: {a} - {b} = {these[0]:+.3f} ({100 * level:g}% interval {these[1]:+.3f} to "
            f"{these[2]:+.3f}): {word(these, lower)}"
            + (", also with laws resampled" if holds else
               f"; with laws resampled {others[1]:+.3f} to {others[2]:+.3f}"))


def medians(rows: list[Row], columns: list[str], names=("f", "d1", "d2")) -> list[str]:
    out = [f"{'median error as a share':<34}" + "".join(f"{n:>10}" for n in names)]
    for group in dict.fromkeys(tuple(r[c] for c in columns) for r in rows):
        mine = [r for r in rows if tuple(r[c] for c in columns) == group]
        out.append(f"{' '.join(str(g) for g in group):<34}"
                   + "".join(f"{10 ** np.median([r[n] for r in mine]):>10.2g}" for n in names))
    return out


def race_report(rows: list[Row]) -> str:
    out = medians(rows, ["noise", "seconds", "arm"]) + [""]
    for noise in RACE_NOISE:
        for seconds in SECONDS:
            mine = [r for r in rows if (r["noise"], r["seconds"]) == (noise, seconds)]
            steps = {m: int(np.median([r["steps"] for r in mine if r["arm"] == m])) for m in cv.METHODS}
            loss = {m: f"{np.median([r['training_loss'] for r in mine if r['arm'] == m]):.1e}" for m in cv.METHODS}
            out.append(f"noise {noise:g}, {seconds:g} s: median steps {steps}, training loss {loss}")
    out += ["", f"VERDICTS at {SECONDS[-1]:g} s, log10 error of f, four comparisons at 98.75%"]
    for noise in RACE_NOISE:
        mine = [r for r in rows if r["noise"] == noise and r["seconds"] == SECONDS[-1]]
        for a, b in (("gauss_newton", "adam"), ("newton", "gauss_newton")):
            out.append(line(f"noise {noise:g}", mine, a, b, lambda r: r["f"], 0.9875))
    out += ["", "for information, log10 error of f'', 95%"]
    for noise in RACE_NOISE:
        mine = [r for r in rows if r["noise"] == noise and r["seconds"] == SECONDS[-1]]
        out.append(line(f"noise {noise:g}", mine, "gauss_newton", "adam", lambda r: r["d2"], 0.95))
    return "\n".join(out)


def smooth_report(rows: list[Row]) -> str:
    out = medians(rows, ["noise", "arm"]) + ["", "VERDICTS, all noise levels together, three comparisons at 98.33%"]
    out += [line("log10 error of f", rows, "bend", b, lambda r: r["f"], 1 - 0.05 / 3)
            for b in ("none", "decay", "spline")]
    out += ["", "for information, 95%"]
    out += [line("log10 error of f''", rows, "bend", b, lambda r: r["d2"], 0.95)
            for b in ("none", "decay", "spline")]
    for noise in SMOOTH_NOISE:
        mine = [r for r in rows if r["noise"] == noise]
        out.append(line(f"noise {noise:g}, log10 error of f", mine, "bend", "none", lambda r: r["f"], 0.95))
    return "\n".join(out)


def _inside(r: Row) -> float:
    e = r["approximation"]["inside"]["nrmse"]
    return HIGHEST if e is None else float(np.clip(np.log10(max(e, 1e-300)), LOWEST, HIGHEST))


def _whole(r: Row) -> float:
    e = r["approximation"]["whole"]["nrmse"]
    return HIGHEST if e is None else float(np.clip(np.log10(max(e, 1e-300)), LOWEST, HIGHEST))


def search_report(rows: list[Row]) -> str:
    out = [f"{'noise, arm':<16}{'runs':>6}{'the law':>9}{'close':>8}{'close inside':>14}{'median NRMSE':>14}"]
    for noise, arm in product(SEARCH_NOISE, SEARCH_ARMS):
        mine = [r for r in rows if (r["noise"], r["arm"]) == (noise, arm)]
        out.append(f"{f'{noise:g} {arm}':<16}{len(mine):>6}{sum(r['recovery'] in FOUND for r in mine):>9}"
                   f"{sum(r['closeness'] == 'close' for r in mine):>8}"
                   f"{sum(r['closeness_inside'] == 'close' for r in mine):>14}"
                   f"{10 ** np.median([_whole(r) for r in mine]):>14.3g}")
    out += ["", "VERDICTS, two outcomes, each with two comparisons at 97.5%", "approximation: log10 NRMSE, whole domain"]
    out += [line("  approximation", rows, "bend", b, _whole, 0.975) for b in ("raw", "spline")]
    out += ["recovery: share of runs that found the law"]
    out += [line("  recovery", rows, "bend", b, lambda r: float(r["recovery"] in FOUND), 0.975, lower=False)
            for b in ("raw", "spline")]
    out += ["", "for information, 95%"]
    for a, b in (("none", "raw"), ("spline", "raw"), ("bend", "none")):
        out.append(line("approximation", rows, a, b, _whole, 0.95))
        out.append(line("approximation inside the data", rows, a, b, _inside, 0.95))
        out.append(line("recovery", rows, a, b, lambda r: float(r["recovery"] in FOUND), 0.95, lower=False))
    return "\n".join(out)


def symmetry_report(rows: list[Row], thresholds: dict[str, float]) -> str:
    judged = []
    for r in rows:
        cut = thresholds[f"{r['smoother']} {r['detector']}"]
        right = verdict_of(r["share"], cut) == SYMMETRY_LAWS[r["law"]].parity
        judged.append({**r, "arm": f"{r['smoother']} {r['detector']}", "right": float(right)})
    kinds = {"plain": lambda r: not SYMMETRY_LAWS[r["law"]].shifted, "shifted": lambda r: SYMMETRY_LAWS[r["law"]].shifted}
    noises = list(dict.fromkeys(r["noise"] for r in rows))
    out = [f"{'share right':<20}{'cut':>7}{'all':>7}" + "".join(f"{k:>9}" for k in kinds) + "".join(f"{n:>8g}" for n in noises)]
    for arm in dict.fromkeys(r["arm"] for r in judged):
        mine = [r for r in judged if r["arm"] == arm]
        groups = [mine, *([r for r in mine if test(r)] for test in kinds.values()),
                  *([r for r in mine if r["noise"] == n] for n in noises)]
        cells = [f"{np.mean([r['right'] for r in g]):.0%}" for g in groups]
        out.append(f"{arm:<20}{thresholds[arm]:>7.3f}{cells[0]:>7}" + "".join(f"{c:>9}" for c in cells[1:3])
                   + "".join(f"{c:>8}" for c in cells[3:]))
    out += ["", "VERDICTS, share of right answers, two comparisons at 97.5%"]
    out += [line("network", judged, "network bend", f"network {b}", lambda r: r["right"], 0.975, lower=False)
            for b in ("values", "affine")]
    out += ["", "for information, 95%"]
    out.append(line("spline", judged, "spline bend", "spline affine", lambda r: r["right"], 0.95, lower=False))
    out.append(line("affine", judged, "network affine", "spline affine", lambda r: r["right"], 0.95, lower=False))
    return "\n".join(out)


COMMANDS = {
    "race": (race_job, race_report, RACE_NOISE),
    "smooth": (smooth_job, smooth_report, SMOOTH_NOISE),
    "search": (search_job, search_report, SEARCH_NOISE),
    "symmetry": (symmetry_job, symmetry_report, (0.0, 0.03, 0.1)),
}


def _lost(*args) -> list[Row]:
    raise RuntimeError(f"a process died in {args[:-1]}") from args[-1]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m physlaw.second_order", description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("experiment", choices=COMMANDS)
    parser.add_argument("--seeds", type=int, nargs="+", required=True)
    parser.add_argument("--jobs", type=int, default=4, help="parallel processes")
    parser.add_argument("--budget", type=int, default=BUDGET, help="evaluations per search")
    parser.add_argument("--log", required=True, help="continued if it exists")
    args = parser.parse_args(argv)
    work, report, noises = COMMANDS[args.experiment]
    seeds = list(dict.fromkeys(args.seeds))
    if args.jobs < 1 or args.budget < 1 or min(seeds) < 0:
        parser.error("--jobs and --budget must be at least 1, and seeds cannot be negative")
    laws = list(SYMMETRY_LAWS if args.experiment == "symmetry" else BALANCED_DEV)
    plan: dict = {"experiment": args.experiment, "laws": laws, "seeds": seeds, "noise": list(noises)}
    keys = [list(k) for k in product(laws, seeds, noises)]
    extra: tuple = ()
    if args.experiment == "search":
        plan["budget"] = args.budget
        keys, extra = [[*k, arm] for k in keys for arm in SEARCH_ARMS], (args.budget,)
    try:
        if args.experiment == "symmetry" and Path(args.log).exists():
            plan["thresholds"] = runlog.plan_of(args.log).get("thresholds")
        elif args.experiment == "symmetry":
            plan["thresholds"] = calibrate(args.jobs)  # before any named law is seen
        runlog.start(args.log, plan)
    except ValueError as err:
        parser.error(str(err))
    runlog.run([(k, (*k, *extra)) for k in keys], work, _lost, args.jobs, args.log)
    rows = runlog.finished(args.log, keys)
    text = report(rows, plan["thresholds"]) if args.experiment == "symmetry" else report(rows)
    if len(seeds) < FEWEST_SEEDS:
        text += f"\nNO VERDICT: it needs at least {FEWEST_SEEDS} seeds"
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
