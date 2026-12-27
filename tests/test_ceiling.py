from dataclasses import replace

import numpy as np
import pytest

from physlaw import ceiling
from physlaw.curvature import true_curve
from physlaw.expr import X, const, evaluate, jet, node, skeleton
from physlaw.fitness import BudgetExhausted, Counter, nmse, target_values, y_scale
from physlaw.fitting import fit_constants
from physlaw.phase4 import data_for
from physlaw.tasks import BALANCED_TEST, CEILING_LAWS, LAWS

XS = np.linspace(0.5, 7.5, 40)


@pytest.mark.parametrize("law", [n for n in LAWS if n not in BALANCED_TEST])
def test_derivatives_of_a_tree_agree_with_sympy(law):
    e = LAWS[law].expr
    for got, want in zip(jet(e, XS, 2), true_curve(e, XS), strict=True):
        np.testing.assert_allclose(got, want, rtol=1e-8, atol=1e-8)


@pytest.mark.parametrize("e", [
    node("pow", node("sub", X, const(3)), const(2)),  # negative base, whole exponent
    node("pow", const(1.7), X),
    node("pow", X, X),
    node("div", const(2), node("sub", X, const(9))),
    node("log", node("mul", X, X)),
    const(4),
])
def test_derivatives_of_other_shapes(e):
    for got, want in zip(jet(e, XS, 2), true_curve(e, XS), strict=True):
        assert got.shape == XS.shape
        np.testing.assert_allclose(got, want, rtol=1e-8, atol=1e-8)


def test_a_power_of_zero_or_one_has_finite_derivatives_at_zero():
    at = np.array([0.0, 1.0])
    f, d1, d2 = jet(node("pow", X, const(1)), at, 2)
    assert d1.tolist() == [1, 1] and d2.tolist() == [0, 0]
    assert jet(node("pow", X, const(2)), at, 2)[2].tolist() == [2, 2]


def test_order_one_leaves_out_the_second_derivative():
    assert len(jet(X, XS, 1)) == 2


def test_the_new_laws_are_new_and_defined_everywhere():
    assert len(CEILING_LAWS) == 10
    others = {skeleton(l.expr) for n, l in LAWS.items() if n not in CEILING_LAWS}
    for law in CEILING_LAWS.values():
        assert skeleton(law.expr) not in others
        assert np.isfinite(evaluate(law.expr, XS)).all() and np.ptp(evaluate(law.expr, XS)) > 0.5


@pytest.fixture
def data():
    return data_for("cooling", 9930, 0.03, False)


def test_the_error_is_the_weighted_mean_of_the_three_errors(data):
    law, wrong = LAWS["cooling"].expr, node("mul", const(2), X)
    matched = ceiling.with_truth(data, law, 2, 10.0).train
    x = data.train.x
    truth = true_curve(law, x)
    parts = [np.mean((2 * x - data.train.y) ** 2) / np.var(data.train.y),
             np.mean((2 - truth[1]) ** 2) / np.mean(truth[1] ** 2),
             np.mean(truth[2] ** 2) / np.mean(truth[2] ** 2)]
    got = nmse(target_values(wrong, matched, Counter(9)), matched.y, y_scale(matched))
    assert got == pytest.approx((parts[0] + 10 * parts[1] + 10 * parts[2]) / 21)


def test_every_derivative_costs_one_evaluation(data):
    law = LAWS["cooling"].expr
    for order in (1, 2):
        counter = Counter(order + 1)
        split = ceiling.with_truth(data, law, order, 1.0).train
        target_values(law, split, counter)
        assert counter.spent == order + 1
        with pytest.raises(BudgetExhausted):
            target_values(law, split, counter)
        assert counter.spent == order + 1


def test_plain_data_costs_one_evaluation_and_gives_plain_values(data):
    counter = Counter(5)
    law = LAWS["cooling"].expr
    np.testing.assert_array_equal(target_values(law, data.train, counter), evaluate(law, data.train.x))
    assert counter.spent == 1


def test_only_the_fitness_sees_derivatives_never_the_selection_or_the_test(data):
    matched = ceiling.with_truth(data, LAWS["cooling"].expr, 2, 1.0)
    assert matched.validation is data.validation and matched.test is data.test
    n = len(data.train.x)
    assert len(matched.train.y) == 3 * n and len(matched.holdout.y) == 3 * len(data.holdout.x)
    # the holdout is measured in the units of the training points
    assert matched.holdout.factors == matched.train.factors


def test_true_slopes_give_better_constants_on_noisy_data(data):
    law = LAWS["cooling"].expr
    start = node("add", const(1), node("mul", const(4), node("exp", node("mul", const(-0.4), X))))
    x = np.linspace(0.5, 7.5, 100)
    def miss(split):
        found, _ = fit_constants(start, split, Counter(1000))
        return np.max(np.abs(evaluate(found, x) - evaluate(law, x)))
    assert miss(ceiling.with_truth(data, law, 1, 100.0).train) < miss(data.train) / 2


def rows(gain, laws=10, seeds=20):
    rng = np.random.default_rng(1)
    out = []
    for law in range(laws):
        for seed in range(seeds):
            for noise in ceiling.NOISE:
                luck = rng.random()
                for arm, extra in (("values", 0), ("slope", gain), ("both", 0)):
                    found = luck < 0.3 + extra
                    out.append({"arm": arm, "law": str(law), "seed": seed, "noise": noise,
                                "recovery": "recovered" if found else "different",
                                "closeness": "close", "closeness_inside": "close",
                                "approximation": {k: {"nrmse": 0.001} for k in ("whole", "inside")}})
    return out


@pytest.mark.parametrize("gain,word", [(0.3, "GO ON"), (0.0, "STOP"), (0.03, "STOP"), (-0.2, "STOP")])
def test_the_study_goes_on_only_after_a_clear_gain_of_five_points(gain, word):
    assert ceiling.decision(rows(gain)).startswith(word)


def test_the_best_weight_finds_most_laws_and_then_has_the_lower_error():
    def run(arm, found, error):
        return {"arm": arm, "recovery": "recovered" if found else "different",
                "approximation": {"whole": {"nrmse": error}}}
    log = [run("slope 1", 1, .1), run("slope 1", 0, .1), run("slope 10", 1, .01), run("slope 10", 0, .1),
           run("slope 100", 0, 1e-5), run("slope 100", 0, 1e-5)]
    assert ceiling.best_weight(log, "slope") == 10


def test_a_job_is_repeatable_and_every_arm_sees_the_same_noisy_data():
    first = ceiling.job("cooling", 9930, 0.01, "slope", 1.0, 1500)
    assert first == ceiling.job("cooling", 9930, 0.01, "slope", 1.0, 1500)
    assert first[0]["arm"] == "slope" and first[0]["recovery"] and first[0]["evaluations"] <= 1500


def test_values_only_is_the_old_search():
    from physlaw.second_order import search_job
    old = search_job("cooling", 9930, 0.01, "raw", 1500)[0]
    new = ceiling.job("cooling", 9930, 0.01, "values", 0.0, 1500)[0]
    assert new["equation"] == old["equation"]


@pytest.mark.filterwarnings("error")
def test_a_formula_that_overflows_is_rejected_quietly(data):
    matched = ceiling.with_truth(data, LAWS["cooling"].expr, 2, 100.0).train
    huge = node("mul", const(1e308), X)
    assert nmse(target_values(huge, matched, Counter(9)), matched.y, matched.scale) == np.inf


def test_the_chosen_weights_are_those_of_the_tuning_log():
    from pathlib import Path

    from physlaw import runlog
    log = str(Path(__file__).parents[1] / "results/true-derivatives/tuning.jsonl")
    rows = [r for lines in runlog._lines(log)[1].values() for r in lines]
    assert len(rows) == 480
    assert ceiling.CHOSEN == {"values": 0.0, **{a: ceiling.best_weight(rows, a) for a in ("slope", "both")}}
