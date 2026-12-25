"""Experiment A: does searching a trained network's output beat searching raw data?"""

import argparse
import dataclasses
import sys
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from itertools import product

import numpy as np
from scipy.interpolate import make_smoothing_spline

from physlaw.expr import Node, const, node
from physlaw.fitness import Counter
from physlaw.fitting import fit_constants
from physlaw.gate import search_and_judge
from physlaw.network import train_network
from physlaw.recovery import Undecided, is_recovered
from physlaw.tasks import DEV_LAWS, Data, Split, make_data

ARMS = ("raw", "network", "spline")
GRID_POINTS = 200


@dataclass(frozen=True)
class ArmResult:
    arm: str
    law: str
    seed: int
    noise: float
    ceiling: bool
    recovered: bool
    undecided: bool
    test_nmse: float
    expression: str


def search_data(arm: str, data: Data, rng: np.random.Generator) -> Data:
    """Only the training target changes, so every arm is selected on the same real data."""
    if arm == "raw":
        return data
    x, y = data.train.x, data.train.y
    if arm == "network":
        smooth = train_network(x, y, rng).predict
    elif arm == "spline":
        smooth = make_smoothing_spline(x, y)  # smoothness chosen by cross-validation
    else:
        raise ValueError(f"unknown arm {arm!r}")
    grid = np.linspace(x.min(), x.max(), GRID_POINTS)
    return dataclasses.replace(data, train=Split(grid, smooth(grid)))


def _arm_data(arm: str, law: str, seed: int, noise: float) -> Data:
    data = make_data(DEV_LAWS[law], np.random.default_rng([seed, 0]), noise)
    return search_data(arm, data, np.random.default_rng([seed, 2]))


def ceiling(arm: str, law: str, seed: int, noise: float) -> bool:
    """Would the correct formula, fitted to this arm's target, count as recovered?"""
    return _ceiling(law, _arm_data(arm, law, seed, noise))


def _fixed_squares(e: Node) -> Node:
    """Write x**2 as x*x, so fitting cannot move the 2."""
    if e.op == "pow" and e.children[1] == const(2.0):
        return node("mul", e.children[0], e.children[0])
    return Node(e.op, tuple(_fixed_squares(c) for c in e.children), e.value)


def _ceiling(law: str, data: Data) -> bool:
    target = DEV_LAWS[law]
    fitted, _ = fit_constants(_fixed_squares(target.expr), data.train, Counter(1000), max_evals=1000)
    try:
        return is_recovered(fitted, target, data.test)
    except Undecided:
        return False


def run_arm(arm: str, law: str, seed: int, noise: float, budget: int) -> ArmResult:
    data = _arm_data(arm, law, seed, noise)
    r = search_and_judge(law, seed, data, budget)
    return ArmResult(
        arm, law, seed, noise, _ceiling(law, data), r.recovered, r.undecided, r.test_nmse, r.expression
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m physlaw.distill", description=__doc__)
    parser.add_argument("--seeds", type=int, nargs="+", required=True)
    parser.add_argument("--noise", type=float, nargs="+", required=True)
    parser.add_argument("--laws", nargs="+", choices=DEV_LAWS, default=list(DEV_LAWS))
    parser.add_argument("--budget", type=int, default=100_000, help="evaluations per run")
    parser.add_argument("--jobs", type=int, default=4, help="parallel processes")
    args = parser.parse_args(argv)

    runs = list(product(ARMS, args.laws, args.seeds, args.noise, [args.budget]))
    with ProcessPoolExecutor(args.jobs) as pool:
        results = list(pool.map(run_arm, *zip(*runs)))
    for r in results:
        status = "recovered" if r.recovered else "undecided" if r.undecided else "missed"
        print(f"{r.noise:<6g} {r.arm:<8} {r.law:<12} {r.seed:<4} {status:<10} "
              f"ceiling={r.ceiling!s:<6} {r.test_nmse:.1e}  {r.expression}")
    print(f"\n{'noise':<6} {'arm':<8} {'recovered':<10} {'ceiling':<8} median test NMSE")
    for noise, arm in product(args.noise, ARMS):
        rs = [r for r in results if r.noise == noise and r.arm == arm]
        hits, top = sum(r.recovered for r in rs), sum(r.ceiling for r in rs)
        error = np.median([r.test_nmse for r in rs])
        print(f"{noise:<6g} {arm:<8} {hits:>3}/{len(rs):<6} {top:>3}/{len(rs):<4} {error:.1e}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
