import hashlib
import json
from collections import Counter
from types import SimpleNamespace

import numpy as np
import pytest

from physlaw import pilot
from physlaw.advice import rule_advice
from physlaw.families import FAMILIES
from physlaw.phase4 import Settings, run_arm
from physlaw.pilot import accuracy_interval, main, repeats, snapshots
from physlaw.tasks import BALANCED_DEV, BALANCED_TEST

SEEDS = [1, 2]


@pytest.fixture
def run(tmp_path, monkeypatch, server):
    monkeypatch.setattr(pilot, "MODEL_SHA256", hashlib.sha256(b"weights").hexdigest())
    monkeypatch.setattr("physlaw.llm._pause", lambda s: None)
    monkeypatch.setattr("physlaw.local._pause", lambda s: None)
    here = ["--budget", "600", "--jobs", "4", "--server", server.url, "--model", server.model_path]

    def go(*extra, log="log.jsonl"):
        code = main(["--seeds", *map(str, SEEDS), *here, "--record", str(tmp_path / "record.jsonl"),
                     "--log", str(tmp_path / log), *extra])
        return code, tmp_path / log

    def trial(*extra, n="5", record="trial.jsonl"):
        return main(["--trial", n, *here, "--record", str(tmp_path / record), *extra])

    go.trial = trial
    return go


def test_snapshots_are_what_an_advisor_sees_in_a_uniform_own_run():
    taken = snapshots("log_square", 1, 0.01, 4_000)
    assert [s.round for s in taken] == [2, 5]
    plain = run_arm("uniform_own", "log_square", 1, 0.01, 4_000)
    assert [s.fitness for s in taken] == [plain["rounds"][i]["fitness"] for i in (0, 3)]
    asked = run_arm("combined", "log_square", 1, 0.01, 4_000, Settings(0.2),
                    lambda e: np.zeros(5))
    # Zero advice and equal scores are not the same split, but round 1 is shared.
    assert json.dumps(asked["rounds"][1]["evidence"]) == json.dumps(pilot.asdict(taken[0].evidence))


def test_snapshots_refuse_test_laws():
    with pytest.raises(ValueError, match="test law"):
        snapshots(next(iter(BALANCED_TEST)), 1, 0.0, 100)


def test_repeats_are_a_tenth_and_cover_both_rounds_and_noise_levels():
    chosen = repeats(320)
    assert len(chosen) == len(set(chosen)) == 32 and chosen == repeats(320)
    assert max(chosen) < 320
    # The order is law, seed, noise, round: both rounds and both noise levels appear.
    assert len({i % 4 for i in chosen}) == 4


def test_a_constant_answer_scores_exactly_chance():
    right = {(law, s, n, r): float(f == "power")
             for law, f in BALANCED_DEV.items() for s in SEEDS for n in (0.0, 0.01) for r in (2, 5)}
    mean, low, high = accuracy_interval(right)
    assert (mean, low, high) == pytest.approx((0, 0, 0), abs=1e-12)


def test_a_perfect_answer_scores_eighty_points_above_chance():
    right = {(law, s, 0.0, 2): 1.0 for law in BALANCED_DEV for s in SEEDS}
    assert accuracy_interval(right) == pytest.approx((0.8, 0.8, 0.8))


def test_constant_model_fails_the_pilot(run, capsys):
    code, log = run()
    out = capsys.readouterr().out
    assert code == 1 and out.strip().splitlines()[-1] == "FAIL"
    rows = [json.loads(line) for line in log.read_text().splitlines()]
    assert len(rows) == 10 * 2 * 2 * 2
    assert Counter(r["law"] for r in rows) == {law: 8 for law in BALANCED_DEV}
    r = rows[0]
    assert r["advice"] == [-1, 1, -1, -1, -1] and r["right"] == 0
    assert sum(r["again"] is not None for r in rows) == 8
    for r in rows:
        assert r["rule"] == rule_advice(pilot.evidence_from(r["evidence"])).tolist()


def test_perfect_model_passes(run, monkeypatch, capsys):
    monkeypatch.setattr(pilot, "BALANCED_DEV", {law: "power" for law in BALANCED_DEV})
    code, _ = run()
    assert code == 0 and capsys.readouterr().out.strip().endswith("PASS")


def test_garbage_is_counted_and_scores_chance(run, server, capsys):
    server.replies = [server.answer(text="garbage")]
    code, log = run()
    assert code == 1
    assert {json.loads(line)["right"] for line in log.read_text().splitlines()} == {0.2}
    assert "bad answers after a retry" in capsys.readouterr().out


def test_an_error_stops_the_pilot_and_a_second_start_resumes(run, server, tmp_path, capsys):
    server.replies = [server.answer()] * 10 + ["hang up"]
    code, log = run()
    assert code == 2 and not log.exists()
    assert "again" in capsys.readouterr().err
    kept = sum('"kind": "answer"' in x for x in (tmp_path / "record.jsonl").read_text().splitlines())
    assert kept == 10
    server.replies, before = [server.answer()], len(server.sent)
    code, log = run()
    assert code == 1 and log.exists()
    fresh = len(server.sent) - before
    assert kept + fresh <= 80 + 8
    run(log="second.jsonl")
    assert len(server.sent) == before + fresh


def test_one_request_at_a_time(run, server):
    run()
    assert len(server.sent) > 50 and server.most_active == 1


def test_command_cannot_build_the_paid_client(run, server, monkeypatch):
    """conftest makes the paid client fail loudly."""
    monkeypatch.setenv("ANTHROPIC_API_KEY", "not-a-key")
    assert run()[0] == 1 and run.trial() == 0
    assert not hasattr(pilot, "LLMConfig") and "x-api-key" not in json.dumps(server.sent)


def test_dry_run_sends_nothing(run, server, capsys):
    server.stop()
    code, log = run("--dry-run")
    out = capsys.readouterr().out
    assert code == 0 and not server.sent and not log.exists()
    assert "questions" in out and '"residuals"' in out and "one JSON object" in out


def test_the_wrong_model_is_refused_before_anything_runs(run, server, monkeypatch, capsys):
    monkeypatch.setattr(pilot, "MODEL_SHA256", "0" * 64)
    monkeypatch.setattr(pilot, "snapshots", None)
    assert run()[0] == 2 and run.trial() == 2
    assert "SHA-256" in capsys.readouterr().err and not server.sent


def test_options_reach_the_model(run, server):
    run.trial("--thinking", "0", "--no-schema", n="1")
    ((_, body),) = server.sent
    assert body["reasoning_budget_tokens"] == 0 and "response_format" not in body


@pytest.mark.parametrize("extra", [["--server", "http://example.com"], ["--thinking", "-1"],
                                   ["--thinking", "4096"], ["--jobs", "0"]])
def test_bad_options_are_refused(run, server, extra):
    with pytest.raises(SystemExit):
        run(*extra)
    assert not server.sent


def test_seeds_and_a_new_log_are_required(run, tmp_path):
    with pytest.raises(SystemExit):
        main(["--record", str(tmp_path / "r"), "--log", str(tmp_path / "l")])
    with pytest.raises(SystemExit):
        main(["--seeds", "1", "--record", str(tmp_path / "r")])
    (tmp_path / "old.jsonl").write_text("x")
    with pytest.raises(SystemExit):
        run(log="old.jsonl")
    assert (tmp_path / "old.jsonl").read_text() == "x"


def test_trial_never_shows_the_advice(run, server, tmp_path, capsys, monkeypatch):
    seen = []
    real = pilot.snapshots
    monkeypatch.setattr(pilot, "snapshots", lambda *case: seen.append(case) or real(*case))
    server.replies = [server.answer(text="garbage"), server.answer()]
    assert run.trial() == 0
    out = capsys.readouterr()
    assert "advice" not in out.out + out.err and "accuracy" not in out.out + out.err
    assert "right" not in out.out and not any(f in out.out for f in FAMILIES)
    assert [c[:3] for c in seen] == [(law, 9900, 0.01) for law in pilot.TRIAL_LAWS]
    assert len(server.sent) == 6  # one bad answer was asked again
    assert "valid on the first try 4 of 5" in out.out and "hours" in out.out


def test_trial_says_whether_the_model_was_thinking(run, server, capsys):
    server.replies = [server.answer(thinking="")] * 2 + [server.answer()]
    run.trial()
    assert "with thinking 3 of 5" in capsys.readouterr().out


def test_trial_takes_no_seeds_and_needs_a_new_record(run, server):
    with pytest.raises(SystemExit):
        run.trial("--seeds", "6300")
    run.trial(n="1")
    with pytest.raises(SystemExit):  # old answers would hide the time
        run.trial(n="1")
    assert len(server.sent) == 1


def test_trial_stops_on_a_server_error(run, server, capsys):
    server.replies = ["hang up"]
    assert run.trial() == 2 and "stopped" in capsys.readouterr().err


def report_rows(model, rule):
    return [
        {"law": law, "family": f, "seed": s, "noise": 0.0, "round": 2, "right": model,
         "rule_right": rule, "score_right": rule, "advice": [1, 0, 0, 0, 0], "again": None,
         "fitness": [0.5, 0.1, 0.1, 0.1, 0.1]}
        for law, f in BALANCED_DEV.items() for s in SEEDS
    ]


def test_the_verdict_is_about_the_model_only():
    quiet = SimpleNamespace(failed=lambda: 0)
    assert pilot._report(report_rows(1.0, 0.0), quiet)
    assert not pilot._report(report_rows(0.0, 1.0), quiet)


def test_correlation_uses_scores_within_each_snapshot(capsys):
    rows = report_rows(1.0, 0.0)
    for r in rows[::2]:
        r["fitness"] = [0.95, 0.9, 0.9, 0.9, 0.9]  # better in general, with the same leader
    pilot._report(rows, SimpleNamespace(failed=lambda: 0))
    assert "correlation of advice and scores +1.00" in capsys.readouterr().out


def test_the_interval_is_a_95_percent_interval():
    g = np.random.default_rng(3)
    right = {(law, s, 0.0, 2): float(g.random() < 0.4) for law in BALANCED_DEV for s in range(8)}
    _, low, high = accuracy_interval(right)
    by_law = [np.var([right[law, s, 0.0, 2] for s in range(8)]) / 8 for law in BALANCED_DEV]
    assert high - low == pytest.approx(2 * 1.96 * np.sqrt(sum(by_law)) / 10, rel=0.08)


def test_resampling_laws_sees_an_advisor_that_is_right_on_three_laws_only():
    lucky = list(BALANCED_DEV)[:3]
    right = {(law, s, 0.0, 2): float(law in lucky) for law in BALANCED_DEV for s in range(8)}
    assert accuracy_interval(right)[1] == pytest.approx(0.1)
    mean, low, _ = accuracy_interval(right, over_laws=True)
    assert mean == pytest.approx(0.1) and low < -0.1
    perfect = dict.fromkeys(right, 1.0)
    assert accuracy_interval(perfect, over_laws=True) == pytest.approx((0.8, 0.8, 0.8))


def test_being_right_on_three_laws_by_luck_does_not_pass(capsys):
    lucky = list(BALANCED_DEV)[:3]
    rows = [r | {"right": float(r["law"] in lucky)} for r in report_rows(0.0, 0.0)]
    assert not pilot._report(rows, SimpleNamespace(failed=lambda: 0))
    assert "decides" in capsys.readouterr().out.strip().splitlines()[-1]


def test_pilot_interval_is_unchanged():
    """The numbers were taken before the code moved to phase2."""
    g = np.random.default_rng(3)
    right = {(law, s, 0.0, 2): float(g.random() < 0.4) for law in BALANCED_DEV for s in range(8)}
    assert accuracy_interval(right) == pytest.approx((0.2, 0.1, 0.3))
    assert accuracy_interval(right, over_laws=True) == pytest.approx((0.2, 0.0625, 0.3375))
