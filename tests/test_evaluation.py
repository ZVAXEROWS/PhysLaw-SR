import json

import numpy as np
import pytest

from physlaw import evaluation as ev
from physlaw.expr import X, const, node
from physlaw.tasks import LAWS, Law


def line(slope, offset):
    return node("add", node("mul", const(slope), X), const(offset))


TRUTH = Law("line", line(2.0, 1.0))
SQUARE = node("mul", X, X)


def test_the_wrong_constant_is_close_with_the_right_structure():
    r = ev.assess(line(2.0, 1.5), TRUTH)
    assert r["approximation"]["whole"]["max_error"] == pytest.approx(0.5)
    assert r["approximation"]["whole"]["nrmse"] == pytest.approx(0.5 / np.std(2 * ev.points()), rel=1e-6)
    assert r["closeness"] == "rough" and r["recovery"] == "structure"


def test_a_curve_that_only_crosses_the_truth_is_neither():
    r = ev.assess(SQUARE, TRUTH)
    assert r["closeness"] == "poor" and r["recovery"] == "different"
    # it does meet the truth near x = 2.41, so single points prove nothing
    assert 0 < r["approximation"]["whole"]["within_1pct"] < 0.1


@pytest.mark.parametrize("found, level", [
    (line(2.0, 1.0), "exact"), (line(2.0, 1.005), "recovered"), (line(2.0, 1.5), "structure"),
    (node("mul", const(2.0), X), "different"), (line(-2.0, 1.0), "different"), (None, "none"),
])
def test_levels_of_recovery(found, level):
    assert ev.recovery_level(found, TRUTH) == level


def test_structure_ignores_how_the_formula_is_written():
    # 4 / (1 + 20 exp(-1.5 x)) with other constants, written as 1 / (a + b exp(-c x))
    other = node("div", const(1.0), node("add", const(0.3), node(
        "mul", const(4.0), node("exp", node("mul", const(-1.1), X)))))
    assert ev.recovery_level(other, LAWS["logistic"]) == "structure"
    assert ev.recovery_level(other, LAWS["power"]) == "different"


def test_a_fitted_exponent_is_a_constant_but_a_whole_one_is_structure():
    power = lambda a, p: node("mul", const(a), node("pow", X, const(p)))
    assert ev.recovery_level(power(2.0, 1.4), LAWS["power"]) == "structure"
    assert ev.recovery_level(power(2.0, 2.0), LAWS["power"]) == "different"


def test_good_inside_and_wrong_beyond_are_kept_apart():
    # equal to the truth up to x = 5 for all practical purposes, then it leaves
    bend = node("exp", node("mul", const(8.0), node("sub", X, const(6.0))))
    a = ev.approximate(node("add", line(2.0, 1.0), bend), TRUTH.expr)
    assert a["inside"]["nrmse"] < 1e-3 and a["beyond"]["nrmse"] > 1


def test_a_flat_line_scores_one_and_a_wiggle_shows_in_the_slope():
    mean = const(float(np.mean(2 * ev.points() + 1)))
    assert ev.approximate(mean, TRUTH.expr)["whole"]["nrmse"] == pytest.approx(1.0)
    assert ev.approximate(mean, TRUTH.expr)["whole"]["r2"] == pytest.approx(0.0)
    assert ev.approximate(line(2.0, 1.5), TRUTH.expr)["whole"]["slope_nrmse"] < 1e-6


def test_no_value_somewhere_is_invalid_there_only():
    # log(6 - x) has no value from x = 6 on
    a = ev.approximate(node("log", node("sub", const(6.0), X)), TRUTH.expr)
    assert a["whole"]["nrmse"] is None and a["inside"]["nrmse"] is not None
    assert ev.closeness(a["whole"]["nrmse"]) == "invalid"


def test_the_command_reads_an_old_log_and_leaves_it_alone(tmp_path, capsys):
    log = tmp_path / "old.jsonl"
    rows = [
        {"arm": "a", "law": "exponential", "noise": 0.0, "recovered": True, "expression": "(2.5 * exp((-0.6 * x)))"},
        {"arm": "a", "law": "exponential", "noise": 0.0, "recovered": False, "expression": "(2.51 * exp((-0.62 * x)))"},
        {"arm": "a", "law": "exponential", "noise": 0.0, "recovered": False, "expression": ""},
    ]
    log.write_text("".join(json.dumps(r) + "\n" for r in rows))
    before = log.read_bytes()
    assert ev.main([str(log), "--by", "arm", "--out", str(tmp_path / "new.jsonl")]) == 0
    assert log.read_bytes() == before
    out = [json.loads(s) for s in (tmp_path / "new.jsonl").read_text().splitlines()]
    assert [r["recovery"] for r in out] == ["exact", "structure", "none"]
    assert "not recovered" in capsys.readouterr().out
