"""Would perfect derivatives help the search? docs/true-derivatives-plan.md.

tune  chooses the weight of the derivatives, on the old development laws
run   the experiment: values, + true f', + true f' and f'', on new laws
"""

import argparse
import sys
from dataclasses import asdict, replace
from itertools import product

import numpy as np

from physlaw import runlog
from physlaw.curvature import true_curve
from physlaw.evaluation import FOUND, assess
from physlaw.expr import Node
from physlaw.fitness import MatchedSplit, y_scale
from physlaw.gate import judge
from physlaw.network_experiment import write
from physlaw.phase4 import TUNED, data_for, make_portfolio
from physlaw.second_order import (
    BUDGET, FEWEST_SEEDS, Row, _inside, _whole, compare, line,
)
from physlaw.tasks import BALANCED_DEV, CEILING_LAWS, LAWS, Data

NOISE = (0.01, 0.03)
ORDER = {"values": 0, "slope": 1, "both": 2}  # how many derivatives the fitness sees
WEIGHTS = (0.1, 1.0, 10.0, 100.0)
CHOSEN: dict[str, float] = {"values": 0.0, "slope": 10.0, "both": 100.0}  # by tune
LEVEL = 0.975  # two comparisons
SMALLEST_GAIN = 0.05


def with_truth(data: Data, law: Node, order: int, weight: float) -> Data:
    """The fitness also sees the true derivatives. Validation, which selects, does not change.

    Error = (E0 + weight·E1 + weight·E2) / (1 + order·weight), each part a mean square
    divided by the variance of y, or by the mean square of the true derivative.
    """
    scale, truth = y_scale(data.train), true_curve(law, data.train.x)
    parts = [1.0, *(weight * scale / np.mean(t**2) for t in truth[1 : order + 1])]
    total = (order + 1) / (1 + order * weight)
    factors = tuple(float(np.sqrt(total * p)) for p in parts)

    def match(split):
        wanted = [split.y, *true_curve(law, split.x)[1 : order + 1]]
        y = np.concatenate([f * w for f, w in zip(factors, wanted, strict=True)])
        return MatchedSplit(split.x, y, factors, scale)

    return replace(data, train=match(data.train), holdout=match(data.holdout))


def job(law: str, seed: int, noise: float, arm: str, weight: float, budget: int) -> list[Row]:
    data = data_for(law, seed, noise, False)
    if ORDER[arm]:
        data = with_truth(data, LAWS[law].expr, ORDER[arm], weight)
    portfolio = make_portfolio("softmax", data, seed, budget, TUNED["softmax"])
    portfolio.run()
    best = portfolio.best.expr if portfolio.best else None
    result = asdict(judge(law, seed, portfolio.best, portfolio.history, data))
    return [{"arm": arm, "weight": weight, "noise": noise, "budget": budget,
             "evaluations": portfolio.counter.spent, **result,
             "equation": write(best) if best else None, **assess(best, LAWS[law])}]


def found(r: Row) -> float:
    return float(r["recovery"] in FOUND)


def best_weight(rows: list[Row], arm: str) -> float:
    """The most laws found; if equal, the lower mean log10 error over the whole range."""
    def score(weight: float) -> tuple[float, float]:
        mine = [r for r in rows if r["arm"] == f"{arm} {weight:g}"]
        if not mine:
            return -1.0, 0.0
        return sum(found(r) for r in mine), -float(np.mean([_whole(r) for r in mine]))

    return max(WEIGHTS, key=score)


def decision(rows: list[Row]) -> str:
    """GO ON only if an arm is better on new seeds, and by at least SMALLEST_GAIN."""
    gains = {a: compare(rows, a, "values", found, LEVEL)[0] for a in ("slope", "both")}
    good = [a for a, (mean, low, _) in gains.items() if low > 1e-9 and mean >= SMALLEST_GAIN - 1e-9]
    if good:
        return f"GO ON: a clear gain of at least 5 points with {' and '.join(good)}"
    if all(high < SMALLEST_GAIN for _, _, high in gains.values()):
        return "STOP: gains of 5 points or more are outside both intervals"
    return "STOP: no clear gain of at least 5 points was shown"


def table(rows: list[Row], keys: tuple[str, ...]) -> list[str]:
    out = [f"{', '.join(keys):<30}{'runs':>6}{'the law':>9}{'close':>7}{'close inside':>14}{'median NRMSE':>14}"]
    for group in dict.fromkeys(tuple(r[k] for k in keys) for r in rows):
        mine = [r for r in rows if tuple(r[k] for k in keys) == group]
        out.append(f"{' '.join(str(g) for g in group):<30}{len(mine):>6}{int(sum(map(found, mine))):>9}"
                   f"{sum(r['closeness'] == 'close' for r in mine):>7}"
                   f"{sum(r['closeness_inside'] == 'close' for r in mine):>14}"
                   f"{10 ** np.median([_whole(r) for r in mine]):>14.3g}")
    return out


def report(rows: list[Row]) -> str:
    out = [*table(rows, ("noise", "arm")), "", *table(rows, ("law", "arm")), "",
           "VERDICTS, recovery: share of runs that found the law, two comparisons at 97.5%"]
    out += [line("recovery", rows, a, "values", found, LEVEL, lower=False) for a in ("slope", "both")]
    out += [decision(rows), "", "for information, 95%"]
    out.append(line("recovery", rows, "both", "slope", found, 0.95, lower=False))
    for a in ("slope", "both"):
        out.append(line("log10 NRMSE, whole range", rows, a, "values", _whole, 0.95))
        out.append(line("log10 NRMSE, inside the data", rows, a, "values", _inside, 0.95))
        for noise in NOISE:
            mine = [r for r in rows if r["noise"] == noise]
            out.append(line(f"noise {noise:g}, recovery", mine, a, "values", found, 0.95, lower=False))
    out.append(f"undecided: {sum(r['undecided'] for r in rows)} of {len(rows)}")
    return "\n".join(out)


def tuning_report(rows: list[Row]) -> str:
    chosen = [f"chosen for {a}: {best_weight(rows, a):g}" for a in ("slope", "both")]
    return "\n".join([*table(rows, ("arm",)), "", *chosen])


def _lost(*args) -> list[Row]:
    raise RuntimeError(f"a process died in {args[:-1]}") from args[-1]


def tuning_job(law: str, seed: int, noise: float, arm: str, weight: float, budget: int) -> list[Row]:
    return [{**r, "arm": f"{arm} {weight:g}"} for r in job(law, seed, noise, arm, weight, budget)]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m physlaw.ceiling", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=("tune", "run"))
    parser.add_argument("--seeds", type=int, nargs="+", required=True)
    parser.add_argument("--jobs", type=int, default=4, help="parallel processes")
    parser.add_argument("--budget", type=int, default=BUDGET, help="evaluations per search")
    parser.add_argument("--log", required=True, help="continued if it exists")
    args = parser.parse_args(argv)
    seeds = list(dict.fromkeys(args.seeds))
    if args.jobs < 1 or args.budget < 1 or min(seeds) < 0:
        parser.error("--jobs and --budget must be at least 1, and seeds cannot be negative")
    tune = args.command == "tune"
    if not tune and set(CHOSEN) != set(ORDER):
        parser.error("the weights are not chosen yet: run tune first")
    laws = list(BALANCED_DEV if tune else CEILING_LAWS)
    arms = [("slope", w) for w in WEIGHTS] + [("both", w) for w in WEIGHTS] if tune else [
        (a, CHOSEN[a]) for a in ORDER]
    keys = [[law, s, n, *arm] for law, s, n, arm in product(laws, seeds, NOISE, arms)]
    try:
        runlog.start(args.log, {"experiment": f"ceiling {args.command}", "laws": laws, "seeds": seeds,
                                "noise": list(NOISE), "arms": arms, "budget": args.budget})
    except ValueError as err:
        parser.error(str(err))
    runlog.run([(k, (*k, args.budget)) for k in keys], tuning_job if tune else job, _lost, args.jobs, args.log)
    rows = runlog.finished(args.log, keys)
    print(tuning_report(rows) if tune else report(rows))
    if not tune and len(seeds) < FEWEST_SEEDS:
        print(f"NO VERDICT: it needs at least {FEWEST_SEEDS} seeds")
    return 0


if __name__ == "__main__":
    sys.exit(main())
