import json

import numpy as np
import pytest

from physlaw import phase4
from physlaw.families import FAMILIES
from physlaw.phase4 import ARMS, Settings, choose, differences, grid, main, run_arm, verdict
from physlaw.tasks import BALANCED_DEV, BALANCED_TEST

SOFTMAX = Settings(0.2, 0.5)
ADVISED = Settings(0.2, 0.5, 6.0)


def fake(evidence):
    return np.array([1.0, 0.5, 0.0, -0.5, -1.0])


def go(arm, settings=None, advise=None, seed=1, budget=4_000):
    return run_arm(arm, "log_square", seed, 0.01, budget, settings, advise)


def strip(row):
    return {k: v for k, v in row.items() if k not in ("arm", "settings", "rounds")}


def test_arms_and_their_order():
    assert ARMS == (
        "uniform", "uniform_own", "softmax", "llm_only", "combined", "shuffled", "rule"
    )


def test_own_operator_arms_are_identical_through_round_one():
    rows = [go("uniform_own"), go("softmax", SOFTMAX), go("rule", ADVISED)]
    rows += [go(a, ADVISED, fake) for a in ("llm_only", "combined", "shuffled")]
    first = [{k: r["rounds"][0][k] for k in ("weights", "fitness", "spent")} for r in rows]
    assert all(f == first[0] for f in first)
    assert go("uniform")["rounds"][0]["fitness"] != first[0]["fitness"]


def test_combined_with_zero_advice_is_softmax():
    a = go("combined", ADVISED, lambda e: np.zeros(5))
    b = go("softmax", SOFTMAX)
    assert strip(a) == strip(b)
    for x, y in zip(a["rounds"], b["rounds"]):
        assert (x["weights"], x["fitness"], x["spent"]) == (y["weights"], y["fitness"], y["spent"])


def test_llm_only_ignores_fitness():
    w = go("llm_only", ADVISED, fake)["rounds"][-1]["weights"]
    e = np.exp(6.0 * fake(None))
    np.testing.assert_allclose(w, 0.04 + 0.8 * e / e.sum())


def test_shuffled_uses_one_permutation_per_run():
    def advice(seed):
        rounds = go("shuffled", ADVISED, fake, seed)["rounds"]
        return [tuple(r["advice"]) for r in rounds[1:]]

    runs = [advice(s) for s in range(1, 5)]
    for r in runs:
        assert len(set(r)) == 1 and sorted(r[0]) == sorted(fake(None))
    assert len({r[0] for r in runs}) > 1
    p = np.random.default_rng([1, 2]).permutation(5)
    assert runs[0][0] == tuple(fake(None)[p])


def test_rule_arm_asks_the_frozen_rule():
    row = go("rule", ADVISED)
    assert row["rounds"][1]["evidence"]["residuals"][0]["family"] == FAMILIES[0]
    assert all(-1 <= a <= 1 for a in row["rounds"][1]["advice"])


def test_llm_arms_need_an_advisor():
    with pytest.raises(ValueError, match="advisor"):
        go("combined", ADVISED)


def test_rows_hold_the_reported_metrics_as_valid_json():
    row = go("softmax", SOFTMAX)
    json.dumps(row, allow_nan=False)
    assert {"law", "seed", "recovered", "evals_to_recovery", "expression", "undecided", "noise",
            "size", "test_error", "extrapolation_error", "budget"} <= set(row)
    assert row["settings"] == {"epsilon": 0.2, "tau": 0.5, "beta": 0.0}


@pytest.mark.parametrize("law", BALANCED_TEST)
def test_test_laws_are_refused(law):
    with pytest.raises(ValueError, match="--final"):
        run_arm("uniform", law, 0, 0.0, 100)


def test_commands_never_touch_test_laws_without_the_flag(monkeypatch, tmp_path):
    seen = set()
    monkeypatch.setattr(phase4, "_run_all", lambda jobs, *a, **k: seen.update(j[1] for j in jobs) or [])
    monkeypatch.setattr(phase4, "_report_tuning", lambda *a: None)
    monkeypatch.setattr(phase4, "_report_final", lambda *a: None)
    main(["tune", "softmax", "--seeds", "1", "--log", str(tmp_path / "a")])
    main(["final", "--arms", "uniform", "--seeds", "1", "--log", str(tmp_path / "b")])
    assert seen == set(BALANCED_DEV)
    seen.clear()
    main(["final", "--arms", "uniform", "--final", "--seeds", "1", "--log", str(tmp_path / "c")])
    assert seen == {*BALANCED_TEST, "hill"}


def test_grids_match_the_plan():
    assert grid("softmax") == [Settings(e, t) for t in (0.25, 0.5, 1.0) for e in (0.2, 0.4)]
    for arm in ("rule", "combined"):
        assert [(s.epsilon, s.tau, s.beta * s.tau) for s in grid(arm, 0.5)] == [
            (e, 0.5, b) for b in (0.75, 1.5, 3.0) for e in (0.2, 0.4)
        ]
    assert {(s.beta, s.epsilon) for s in grid("llm_only")} == {
        (b, e) for b in (1.0, 2.0, 4.0) for e in (0.2, 0.4)
    }


def test_choose_takes_the_most_wins_then_the_plan_order():
    a, b = Settings(0.2, 1.0, 1.0), Settings(0.4, 0.25, 4.0)
    assert choose({a: 5, b: 4}) == a
    assert choose({a: 5, b: 5}) == b  # larger floor first
    c, d = Settings(0.2, 0.5, 1.0), Settings(0.2, 1.0, 9.0)
    assert choose({c: 5, d: 5}) == d  # then larger tau
    e, f = Settings(0.2, 0.5, 3.0), Settings(0.2, 0.5, 1.0)
    assert choose({e: 5, f: 5}) == f  # then smaller beta


@pytest.mark.parametrize(
    "interval, expected",
    [
        ((0.08, 0.02, 0.14), "win"),
        ((0.02, 0.01, 0.04), "win, too small to matter"),
        ((-0.08, -0.14, -0.02), "loss"),
        ((0.0, -0.04, 0.04), "equivalent"),
        ((0.02, 0.0, 0.04), "equivalent"),
        ((0.02, 1e-18, 0.04), "equivalent"),
        ((0.02, -0.02, 0.06), "inconclusive"),
        ((0.0, -0.05, 0.05), "inconclusive"),
    ],
)
def test_verdict(interval, expected):
    assert verdict(interval, 0.05) == expected


def test_differences_average_noise_per_law_and_seed():
    rows = [
        {"arm": a, "law": law, "seed": s, "noise": n, "recovered": a == "rule" and n == 0.0}
        for a in ("rule", "softmax") for law in ("p", "q") for s in (1, 2) for n in (0.0, 0.01)
    ]
    assert differences(rows, "rule", "softmax", ["p", "q"]) == {"p": [0.5, 0.5], "q": [0.5, 0.5]}


def test_tune_writes_a_log_and_refuses_an_existing_one(tmp_path, capsys):
    log = tmp_path / "t.jsonl"
    args = ["tune", "rule", "--tau", "0.5", "--seeds", "1", "--budget", "300", "--jobs", "2",
            "--log", str(log)]
    main(args)
    assert len(log.read_text().splitlines()) == 6 * 10 * 2
    assert "chosen:" in capsys.readouterr().out
    with pytest.raises(SystemExit):
        main(args)
    with pytest.raises(SystemExit):
        main(["tune", "rule", "--seeds", "1", "--log", str(tmp_path / "u")])  # no --tau


def test_final_rehearses_on_development_laws(tmp_path, capsys):
    main(["final", "--arms", "uniform", "uniform_own", "--seeds", "1", "2", "--budget", "300",
          "--jobs", "2", "--log", str(tmp_path / "f")])
    out = capsys.readouterr().out
    assert "uniform_own - uniform" in out and "rehearsal" in out


def test_final_refuses_arms_without_settings(tmp_path, monkeypatch):
    monkeypatch.setattr(phase4, "TUNED", {})
    with pytest.raises(SystemExit):
        main(["final", "--arms", "softmax", "--seeds", "1", "--log", str(tmp_path / "f")])


def test_tuned_settings_are_on_the_grid():
    softmax, rule = phase4.TUNED["softmax"], phase4.TUNED["rule"]
    assert softmax == Settings(0.4, 0.25) and softmax in grid("softmax")
    assert rule == Settings(0.4, 0.25, 6.0) and rule in grid("rule", softmax.tau)


def test_final_reports_95_percent_intervals(capsys):
    g = np.random.default_rng(0)
    rows = [
        {"arm": a, "law": law, "seed": s, "noise": n, "recovered": bool(g.random() < 0.5),
         "undecided": False}
        for a in ("softmax", "rule") for law in BALANCED_DEV for s in range(8) for n in (0.0, 0.01)
    ]
    phase4._report_final(rows, ["softmax", "rule"], list(BALANCED_DEV), False)
    d = differences(rows, "rule", "softmax", BALANCED_DEV)
    _, low, high = phase4.paired_interval(d, np.random.default_rng(0), level=0.95)
    assert f"{low:+.3f} to {high:+.3f}" in capsys.readouterr().out
