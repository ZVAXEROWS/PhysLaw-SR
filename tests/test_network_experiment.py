import csv
import json
import os
import xml.etree.ElementTree as ET

import numpy as np
import pytest

from physlaw import network_experiment as ne
from physlaw import phase4
from physlaw.expr import evaluate
from physlaw.function_error import points
from physlaw.network import NetworkConfig
from physlaw.network_experiment import generated, main, run_pair
from physlaw.tasks import BALANCED_DEV, BALANCED_TEST, LAWS, make_data

FAST = NetworkConfig(starts=1, max_steps=50)
SMALL = ["run", "--seeds", "1", "2", "--budget", "300", "--jobs", "4", "--starts", "1", "--steps", "30"]


def test_original_pipeline_is_the_existing_search():
    row = run_pair("exp_line", 9900, 0.01, 3000, FAST)[0][0]
    same = phase4.run_arm("softmax", "exp_line", 9900, 0.01, 3000, phase4.TUNED["softmax"])
    assert row["pipeline"] == "original"
    for key in ("recovered", "expression", "evals_to_recovery"):
        assert row[key] == same[key]


def test_only_the_training_points_are_replaced():
    d = make_data(LAWS["exp_line"], np.random.default_rng([9900, 0]), 0.01)
    g, costs = generated(d, 9900, FAST)
    assert g.holdout is d.holdout and g.validation is d.validation and g.test is d.test
    assert len(g.train.x) == len(d.train.x) and (g.train.x[0], g.train.x[-1]) == (d.train.x[0], d.train.x[-1])
    assert np.allclose(np.diff(g.train.x), np.diff(g.train.x)[0]) and np.isfinite(g.train.y).all()
    assert costs["training_seconds"] > 0 and costs["prediction_seconds"] > 0


def test_network_never_sees_the_true_function_or_the_test_split():
    d = make_data(LAWS["exp_line"], np.random.default_rng([9900, 0]), 0.01)
    from dataclasses import replace
    blind = replace(d, test=None, holdout=None)
    assert np.array_equal(generated(blind, 9900, FAST)[0].train.y, generated(d, 9900, FAST)[0].train.y)


def test_a_pair_has_equal_limits_separate_costs_and_reproducible_predictions():
    rows, table = run_pair("exp_line", 9900, 0.01, 2000, FAST)
    assert [r["pipeline"] for r in rows] == ["original", "network"]
    for r in rows:
        c = r["costs"]
        assert c["evaluations"] == 2000 and c["total_seconds"] == pytest.approx(
            c["training_seconds"] + c["prediction_seconds"] + c["search_seconds"])
    assert rows[0]["costs"]["training_seconds"] == 0 < rows[1]["costs"]["training_seconds"]
    assert np.array_equal(table["x"], points())
    assert np.array_equal(table["truth"], evaluate(LAWS["exp_line"].expr, points()))
    for r in rows:
        error = np.abs(table[r["pipeline"]] - table["truth"])
        assert np.mean(error) == pytest.approx(r["errors"]["whole"]["mae"])
        assert np.array_equal(table[f"error_{r['pipeline']}"], error)
    again, _ = run_pair("exp_line", 9900, 0.01, 2000, FAST)
    assert [r["expression"] for r in again] == [r["expression"] for r in rows]


def test_test_laws_need_final():
    with pytest.raises(ValueError, match="--final"):
        run_pair(next(iter(BALANCED_TEST)), 9900, 0.0, 300, FAST)


def test_exact_needs_the_same_formula_and_the_same_constants():
    law = LAWS["exp_line"]
    e = law.expr
    assert ne.is_exact(True, {"max_error": 1e-9}, 5.0)
    assert not ne.is_exact(True, {"max_error": 1e-3}, 5.0)
    assert not ne.is_exact(False, {"max_error": 1e-9}, 5.0)
    assert not ne.is_exact(True, {"max_error": None}, 5.0)
    assert e


def test_command_saves_everything_and_can_be_reported_again(tmp_path, capsys):
    out = tmp_path / "try"
    assert main([*SMALL, "--out", str(out)]) == 0
    printed = capsys.readouterr().out
    assert "development laws: decides nothing" in printed and "VERDICT" in printed
    files = sorted(os.listdir(out / "predictions"))
    assert len(files) == 10 * 2 * 2
    with open(out / "predictions" / files[0]) as f:
        table = list(csv.DictReader(f))
    assert len(table) == 1000 and set(table[0]) == {
        "x", "truth", "original", "network", "error_original", "error_network"}
    report = (out / "report.md").read_text()
    for law in BALANCED_DEV:
        assert f"## {law}" in report
        for noise in ("0", "0.01"):
            assert (out / "plots" / f"{law}_noise{noise}_functions.svg").exists()
            assert (out / "plots" / f"{law}_noise{noise}_errors.svg").exists()
    for name in os.listdir(out / "plots"):
        ET.parse(out / "plots" / name)
    assert (out / "plots" / "all_laws.svg").exists()
    assert "Accuracy" in report and "RMSE" in report and "Exact" in report
    assert main(["report", "--out", str(out)]) == 0
    assert capsys.readouterr().out == printed


def test_an_unfinished_run_continues_and_gives_no_report(tmp_path, capsys):
    out = tmp_path / "try"
    main([*SMALL, "--out", str(out)])
    log = out / "log.jsonl"
    lines = log.read_text().splitlines(keepends=True)
    log.write_text("".join(lines[:-3]))
    assert main(["report", "--out", str(out)]) == 2
    assert main([*SMALL, "--out", str(out)]) == 0 and len(log.read_text().splitlines()) == len(lines)
    with pytest.raises(SystemExit):
        main([*SMALL, "--hidden", "8", "--out", str(out)])


def fake(ratio, law_count=10, invalid=()):
    """Rows where the network's error is `ratio` times that of the original."""
    rows = []
    for law in list(BALANCED_DEV)[:law_count]:
        for seed in range(4):
            for noise in (0.0, 0.01):
                for name, rmse in (("original", 0.1), ("network", 0.1 * ratio * (1 + seed / 50))):
                    whole = {"rmse": None if (law, name) in invalid else rmse}
                    rows.append({"pipeline": name, "law": law, "seed": seed, "noise": noise,
                                 "errors": {"whole": whole}, "output_range": 1.0})
    return rows


def test_verdict_directions():
    assert ne.verdict(fake(0.1))[0] == "the network helps"
    assert ne.verdict(fake(10))[0] == "the network hurts"
    assert ne.verdict(fake(0.97))[0] == "inconclusive"


def test_a_missing_value_counts_as_the_worst_result():
    law = next(iter(BALANCED_DEV))
    fine, broken = (ne.verdict(fake(1, invalid=i))[1][0] for i in ((), [(law, "network")]))
    assert broken > fine + 0.3


def test_a_broken_pipeline_is_recorded_and_leaves_the_other(monkeypatch):
    def broken(*a, **k):
        raise RuntimeError("no")

    monkeypatch.setattr(ne, "generated", broken)
    (a, b), table = run_pair("exp_line", 9900, 0.0, 300, FAST)
    assert a["failed"] is None and b["failed"] == "RuntimeError" and b["errors"]["whole"]["mae"] is None
    assert np.isnan(table["network"]).all()
    json.dumps([a, b], allow_nan=False)
