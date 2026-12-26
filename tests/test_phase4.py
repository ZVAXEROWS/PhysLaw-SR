import hashlib
import json
import os
from concurrent.futures.process import BrokenProcessPool
from dataclasses import replace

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
        row(a, law, s, n, bool(g.random() < 0.5))
        for a in ("softmax", "rule") for law in BALANCED_DEV for s in range(8) for n in (0.0, 0.01)
    ]
    phase4._report_final(rows, ["softmax", "rule"], list(BALANCED_DEV), False)
    d = differences(rows, "rule", "softmax", BALANCED_DEV)
    _, low, high = phase4.paired_interval(d, np.random.default_rng(0), level=0.95)
    assert f"{low:+.3f} to {high:+.3f}" in capsys.readouterr().out


def row(arm, law, seed=1, noise=0.0, won=False, spent=(1, 1, 1, 1, 1), first=None, **extra):
    """A finished run, written by hand. `first` is the fitness after round 1."""
    start = {"round": 1, "fitness": first or [0.5, 0.4, 0.3, 0.2, 0.1], "spent": [1] * 5}
    end = {"round": 10, "fitness": [0.1, 0.2, 0.3, 0.4, 0.5], "spent": list(spent)}
    settings = phase4.TUNED.get(arm)
    return {
        "arm": arm, "law": law, "seed": seed, "noise": noise, "budget": 100, "recovered": won,
        "settings": phase4.asdict(settings) if settings else None, "undecided": False,
        "evals_to_recovery": 40 if won else None, "size": 7, "test_error": 1e-3,
        "extrapolation_error": 1e-2, "rounds": [start, end],
    } | extra


def full(win=lambda arm, law, seed: False, seeds=(1, 2, 3, 4), **extra):
    return [
        row(a, law, s, n, win(a, law, s), **extra)
        for a in phase4.READY_ARMS for law in BALANCED_DEV for s in seeds for n in (0.0, 0.01)
    ]


def report(rows, arms=phase4.READY_ARMS):
    phase4._report_final(rows, list(arms), list(BALANCED_DEV), False)


BEST_POWER, BEST_EXP = [0.1, 0.9, 0.1, 0.1, 0.1], [0.9, 0.1, 0.1, 0.1, 0.1]


def test_misleading_uses_round_one_of_uniform_own():
    law = {"exp_line": "exponential"}

    def group(right, wrong, arm="uniform_own", tie=0):
        first = [BEST_EXP] * right + [BEST_POWER] * wrong + [[0.9, 0.9, 0.1, 0.1, None]] * tie
        return phase4.misleading([row(arm, "exp_line", s, first=f) for s, f in enumerate(first)], law)

    assert group(1, 9) == ["exp_line"]
    assert group(2, 8) == [] and group(1, 4) == []  # exactly 20% is not misleading
    assert group(1, 8, tie=1) == ["exp_line"] and group(1, 7, tie=2) == []  # a tie counts half
    others = [row(a, "exp_line", s, first=BEST_POWER) for a in ("softmax", "uniform") for s in range(9)]
    assert phase4.misleading([*others, row("uniform_own", "exp_line", first=BEST_EXP)], law) == []


def test_own_share():
    families = {"exp_line": "exponential", "pow_decay": "power"}
    rows = [
        row("softmax", "exp_line", spent=(60, 10, 10, 10, 10)),
        row("softmax", "pow_decay", spent=(20, 40, 20, 20, 0)),
        row("rule", "exp_line", spent=(0, 0, 0, 0, 100)),
        row("softmax", "hill", spent=(100, 0, 0, 0, 0)),
    ]
    assert phase4.own_share(rows, "softmax", families) == pytest.approx(0.5)


def test_medians_without_any_recovery_or_formula(capsys):
    report(full(size=None, test_error=None, extrapolation_error=None))
    out = capsys.readouterr().out
    line = next(x for x in out.splitlines() if x.startswith("softmax"))
    assert line.split() == ["softmax", "20.0%", "-", "-", "-", "-"]


def test_medians(capsys):
    rows = full(lambda a, law, s: s == 1)
    for r in rows:
        if r["seed"] == 2:  # a run without a formula is worse than any error
            r["test_error"] = None
    report(rows)
    line = next(x for x in capsys.readouterr().out.splitlines() if x.startswith("rule "))
    assert line.split() == ["rule", "20.0%", "40", "0.001", "0.01", "7"]


@pytest.mark.parametrize("best, expected", [(None, "none"), ([0.1, 0.1, 0.1, 0.1, 0.1], "none")])
def test_misleading_group_can_be_empty(capsys, best, expected):
    rows = full()
    for r in rows:
        right = FAMILIES.index(BALANCED_DEV[r["law"]])
        r["rounds"][0]["fitness"] = best or [float(i == right) for i in range(5)]
    report(rows)
    assert f"misleading early scores (0): {expected}" in capsys.readouterr().out


def test_misleading_group_can_hold_every_law(capsys):
    rows = full()
    for r in rows:
        right = FAMILIES.index(BALANCED_DEV[r["law"]])
        r["rounds"][0]["fitness"] = [float(i == (right + 1) % 5) for i in range(5)]
    report(rows)
    out = capsys.readouterr().out
    assert "misleading early scores (10): " in out and "other laws: none" in out


def test_deciding_and_informative_comparisons_are_apart(capsys):
    assert phase4.DECIDING == (("softmax", "uniform_own"), ("rule", "softmax"))
    report(full())
    out = capsys.readouterr().out
    info, deciding = out.split("DECIDES")
    for pair in ("rule - uniform_own", "softmax - uniform ", "rule - uniform ", "uniform_own - uniform "):
        assert pair in info.split("for information")[1] and pair not in deciding
    assert deciding.index("softmax - uniform_own") < deciding.index("rule - softmax")
    assert "combined" not in out
    assert not any(v in info for v in ("equivalent", "inconclusive", "win", "loss"))


def test_general_claim_needs_both_intervals(capsys):
    lucky = list(BALANCED_DEV)[:2]
    report(full(lambda a, law, s: a == "softmax" and law in lucky))
    main_part = capsys.readouterr().out.split("DECIDES")[1].split("rule - softmax")[0]
    assert ": win\n" in main_part and "no claim beyond these laws" in main_part
    report(full(lambda a, law, s: a == "softmax"))
    main_part = capsys.readouterr().out.split("DECIDES")[1].split("rule - softmax")[0]
    assert ": win\n" in main_part and "no claim" not in main_part and "other laws" in main_part


RUN = ["--seeds", "1", "2", "--budget", "300", "--arms", "uniform", "uniform_own"]


def test_report_from_log_equals_report_after_the_run(tmp_path, capsys):
    log = tmp_path / "f.jsonl"
    main(["final", *RUN, "--jobs", "4", "--log", str(log)])
    first = capsys.readouterr().out
    before = log.read_bytes()
    assert main(["report", *RUN, "--log", str(log)]) == 0
    assert capsys.readouterr().out == first and log.read_bytes() == before


def test_report_refuses_a_log_that_does_not_match(tmp_path, capsys):
    rows = [json.dumps(r) for r in full()]
    log = tmp_path / "f.jsonl"

    def code(lines, *extra):
        log.write_text("\n".join(lines))
        return main(["report", "--seeds", "1", "2", "3", "4", "--budget", "100", *extra,
                     "--log", str(log)])

    assert code(rows) == 0
    a_whole_arm = [r for r in rows if '"arm": "rule"' not in r]
    for bad in (rows[:-1], [*rows, rows[0]], [*rows[:-1], rows[-1][:50]], a_whole_arm, []):
        assert code(bad) == 2
    assert code(rows, "--final") == 2
    other = json.loads(rows[-1])
    other["settings"]["beta"] = 1.0
    assert code([*rows[:-1], json.dumps(other)]) == 2
    assert "does not match" in capsys.readouterr().err
    assert main(["report", "--seeds", "1", "--log", str(tmp_path / "none")]) == 2


def undecided_in(rows, arm, count):
    """Marks runs of one arm that were not recovered, one per seed and law."""
    for r in [r for r in rows if r["arm"] == arm and not r["recovered"]][:count]:
        r["undecided"] = True
    return rows


def deciding(rows, capsys):
    report(rows)
    return capsys.readouterr().out.split("DECIDES")[1].split("recovery rule - softmax")


def test_a_verdict_stands_when_undecided_runs_cannot_change_it(capsys):
    rows = undecided_in(full(lambda a, law, s: a == "softmax"), "uniform_own", 4)
    first, _ = deciding(rows, capsys)
    assert ": win\n" in first and "4 undecided or failed" in first and "same verdict" in first


def test_a_verdict_that_undecided_runs_could_change_is_inconclusive(capsys):
    rows = full()  # all equal, so equivalent
    assert ": equivalent" in deciding(rows, capsys)[0]
    first, second = deciding(undecided_in(rows, "uniform_own", 60), capsys)
    assert ": inconclusive" in first and "equivalent" not in first
    assert ": equivalent" in second and "undecided" not in second  # not one of its arms


def test_the_general_claim_must_survive_undecided_runs(capsys):
    lucky = list(BALANCED_DEV)[:4]
    rows = full(lambda a, law, s: a == "softmax" and law in lucky)
    assert "holds for other laws" in deciding(rows, capsys)[0]
    for r in rows:
        if r["arm"] == "uniform_own" and r["law"] in lucky[1:]:
            r["undecided"] = True
    first, _ = deciding(rows, capsys)
    assert ": win\n" in first and "no claim beyond these laws" in first


def test_a_run_that_raises_is_a_failed_row_and_the_rest_goes_on(tmp_path, monkeypatch, capsys):
    real = phase4.run_arm

    def sometimes(arm, law, seed, *rest):
        if (arm, law, seed) == ("uniform_own", "exp_line", 2):
            raise ZeroDivisionError("numbers")
        return real(arm, law, seed, *rest)

    monkeypatch.setattr(phase4, "run_arm", sometimes)
    log = tmp_path / "f.jsonl"
    assert main(["final", *RUN, "--jobs", "4", "--log", str(log)]) == 0
    out = capsys.readouterr().out
    rows = [json.loads(line) for line in log.read_text().splitlines()]
    failed = [r for r in rows if r["failed"]]
    assert len(rows) == 80 and len(failed) == 2
    for r in failed:
        assert r["failed"] == "ZeroDivisionError" and r["undecided"] and not r["recovered"]
    assert "failed 2" in out
    assert main(["report", *RUN, "--log", str(log)]) == 0 and capsys.readouterr().out == out


def die(*job):
    os._exit(1)


def test_a_killed_worker_stops_the_command(tmp_path, monkeypatch):
    monkeypatch.setattr(phase4, "run_arm", die)
    with pytest.raises(BrokenProcessPool):
        main(["final", *RUN, "--jobs", "2", "--log", str(tmp_path / "f")])


def test_hill_is_shown_but_never_pooled(capsys):
    """The path of the real test, on rows written by hand with the names of development laws."""
    won = {("softmax", "pow_decay", 1), ("softmax", "pow_inverse_line", 1), ("rule", "log_square", 2)}
    rows = full(lambda *key: key in won)
    wild = dict(size=999, test_error=99.0, extrapolation_error=77.0, evals_to_recovery=5)
    hill = [
        row(a, "hill", s, n, True, (100, 0, 0, 0, 0), undecided=False, **wild)
        for a in phase4.READY_ARMS for s in (1, 2, 3, 4) for n in (0.0, 0.01)
    ]
    phase4._report_final(rows + hill, list(phase4.READY_ARMS), list(BALANCED_DEV), True)
    out = capsys.readouterr().out
    lines = [x.split() for x in out.splitlines() if x]
    assert out.startswith("final test")
    assert lines.count(["hill", "4", "4", "4", "4"]) == 2
    assert ["power", "0", "0", "4", "0"] in lines and ["logarithmic", "0", "0", "0", "2"] in lines
    assert ["exponential", "0", "0", "0", "0"] in lines
    assert ["softmax", "20.0%", "40", "0.001", "0.01", "7"] in lines
    decided = out.split("DECIDES")[1]
    for r in hill:
        r["undecided"] = True
    phase4._report_final(rows + hill, list(phase4.READY_ARMS), list(BALANCED_DEV), True)
    again = capsys.readouterr().out
    assert again.split("DECIDES")[1] == decided and "undecided 0, failed 0" in again
    assert "hill: undecided 32, failed 0" in again


def test_the_two_errors_use_their_own_part_of_the_test_data():
    data = phase4.make_data(phase4.LAWS["exp_line"], np.random.default_rng([1, 0]), 0.0)
    y = data.test.y.copy()
    y[phase4.N_TEST_PART:] += 1e6  # only beyond the range of x
    shifted = replace(data, test=phase4.Split(data.test.x, y))
    found = phase4.errors(phase4.LAWS["exp_line"].expr, shifted)
    assert found["test_error"] < 1e-9 and found["extrapolation_error"] > 1


@pytest.fixture
def model(server, monkeypatch):
    """Options that connect a command to the fake local server."""
    monkeypatch.setattr("physlaw.local.MODEL_SHA256", hashlib.sha256(b"weights").hexdigest())
    monkeypatch.setattr("physlaw.llm._pause", lambda s: None)
    monkeypatch.setattr("physlaw.local._pause", lambda s: None)
    return ["--server", server.url, "--model", server.model_path]


SMALL = ["--seeds", "1", "--budget", "300", "--jobs", "4"]


def test_llm_arms_are_tuned_with_the_local_model(server, model, tmp_path, capsys):
    log = tmp_path / "t.jsonl"
    assert main(["tune", "combined", "--tau", "0.25", *SMALL, *model,
                 "--record", str(tmp_path / "r"), "--log", str(log)]) == 0
    rows = [json.loads(line) for line in log.read_text().splitlines()]
    assert len(rows) == 6 * 10 * 2 and {r["settings"]["tau"] for r in rows} == {0.25}
    assert rows[0]["rounds"][1]["advice"] == [-1, 1, -1, -1, -1]
    assert "chosen:" in capsys.readouterr().out and server.sent


def test_llm_arms_need_a_record_and_no_other_arm_talks_to_a_server(server, model, tmp_path):
    with pytest.raises(SystemExit):
        main(["tune", "llm_only", *SMALL, *model, "--log", str(tmp_path / "a")])
    main(["tune", "softmax", *SMALL, *model, "--log", str(tmp_path / "b")])
    assert not server.sent


def test_final_runs_all_seven_arms_and_checks_the_main_claim(server, model, tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(phase4, "TUNED", phase4.TUNED | {
        "llm_only": Settings(0.2, beta=2.0), "combined": Settings(0.2, 0.25, 6.0)})
    log = tmp_path / "f.jsonl"
    options = ["--arms", *ARMS, *SMALL]
    assert main(["final", *options, *model, "--record", str(tmp_path / "r"), "--log", str(log)]) == 0
    out = capsys.readouterr().out
    rows = [json.loads(line) for line in log.read_text().splitlines()]
    assert {r["arm"] for r in rows} == set(ARMS) and not any(r["failed"] for r in rows)
    by = {(r["arm"], r["law"], r["noise"]): r for r in rows}
    assert by["shuffled", "exp_line", 0.0]["settings"] == by["combined", "exp_line", 0.0]["settings"]
    decided = out.split("DECIDES")[1]
    for other in ("softmax", "shuffled", "rule"):
        assert f"combined - {other} " in decided
    assert "main claim: not shown" in decided
    assert main(["report", *options, "--log", str(log)]) == 0 and capsys.readouterr().out == out


def test_the_main_claim_needs_all_three_wins(capsys):
    def rows(losers):
        return [row(a, law, s, n, a == "combined" or a in losers)
                for a in ARMS for law in BALANCED_DEV for s in (1, 2) for n in (0.0, 0.01)]

    report(rows([]), ARMS)
    assert "main claim: holds on these laws" in capsys.readouterr().out
    for other in ("softmax", "shuffled", "rule"):
        report(rows([other]), ARMS)
        assert "main claim: not shown" in capsys.readouterr().out


def test_a_server_outage_stops_the_command_and_is_never_a_failed_run(server, model, tmp_path, capsys):
    server.replies = [server.answer()] * 5 + ["hang up"]
    log = tmp_path / "t.jsonl"
    options = ["tune", "llm_only", *SMALL, *model, "--record", str(tmp_path / "r")]
    assert main([*options, "--log", str(log)]) == 2
    assert "again" in capsys.readouterr().err
    assert not any(json.loads(line)["failed"] for line in log.read_text().splitlines())
    server.replies, before = [server.answer()], len(server.sent)
    assert main([*options, "--log", str(tmp_path / "second")]) == 0
    kept = sum('"kind": "answer"' in x for x in (tmp_path / "r").read_text().splitlines())
    assert len(server.sent) - before == kept - 5


def test_the_approved_test_has_no_llm_arm_by_default(monkeypatch, tmp_path):
    seen = []
    monkeypatch.setattr(phase4, "_run_all", lambda jobs, *a, **k: seen.extend(jobs) or [])
    monkeypatch.setattr(phase4, "_report_final", lambda *a: None)
    main(["final", "--seeds", "1", "--log", str(tmp_path / "a")])
    assert {j[0] for j in seen} == set(phase4.READY_ARMS) and {j[6] for j in seen} == {None}


def test_an_incomplete_main_claim_is_said_and_still_shows_intervals(capsys):
    rows = [row(a, law, s, n, a == "combined") for a in ("softmax", "llm_only", "combined")
            for law in BALANCED_DEV for s in (1, 2) for n in (0.0, 0.01)]
    report(rows, ("softmax", "llm_only", "combined"))
    out = capsys.readouterr().out
    information = out.split("for information")[1].split("DECIDES")[0]
    assert "combined - softmax" in information and "llm_only - softmax" in information
    assert "main claim: needs shuffled, rule" in out
