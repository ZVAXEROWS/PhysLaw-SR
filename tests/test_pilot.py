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


class Model:
    """A fake client that always favors one family, or gives garbage."""

    def __init__(self, family=None, stop_after=None):
        self.family, self.stop_after, self.calls = family, stop_after, 0
        self.messages = self

    def create(self, **request):
        self.calls += 1
        if self.stop_after is not None and self.calls > self.stop_after:
            raise ConnectionError("offline")
        text = "garbage"
        if self.family:
            text = json.dumps(
                {f: {"reason": "r", "advice": 1 if f == self.family else -1} for f in FAMILIES}
            )
        return SimpleNamespace(
            id="m", model="claude-opus-5-6", stop_reason="end_turn",
            content=[SimpleNamespace(type="text", text=text)],
            usage=SimpleNamespace(input_tokens=1000, output_tokens=500),
        )


@pytest.fixture
def run(tmp_path, monkeypatch):
    def go(model, *extra, log="log.jsonl", cap="100"):
        monkeypatch.setattr("physlaw.llm._real_client", lambda: model)
        code = main(["--seeds", *map(str, SEEDS), "--budget", "600", "--jobs", "4", "--cap", cap,
                     "--record", str(tmp_path / "record.jsonl"), "--log", str(tmp_path / log), *extra])
        return code, tmp_path / log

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
    model = Model("power")
    code, log = run(model)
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
    model = Model("power")
    monkeypatch.setattr(pilot, "BALANCED_DEV", {law: "power" for law in BALANCED_DEV})
    code, _ = run(model)
    assert code == 0 and capsys.readouterr().out.strip().endswith("PASS")


def test_garbage_is_counted_and_scores_chance(run, capsys):
    code, log = run(Model())
    out = capsys.readouterr().out
    assert code == 1
    assert {json.loads(line)["right"] for line in log.read_text().splitlines()} == {0.2}
    assert "bad answers after a retry" in out


def test_an_error_stops_the_pilot_and_a_second_start_resumes(run, tmp_path, capsys):
    stopped = Model("power", stop_after=10)
    code, log = run(stopped)
    assert code == 2 and not log.exists()
    assert "again" in capsys.readouterr().err
    paid = sum('"kind": "answer"' in x for x in (tmp_path / "record.jsonl").read_text().splitlines())
    assert paid == 10
    fresh, other = Model("power"), Model("power")
    code, log = run(fresh)
    assert code == 1 and log.exists()
    distinct = fresh.calls + paid
    run(other, log="second.jsonl")
    assert other.calls == 0 and distinct <= 80 + 8


def test_the_cap_stops_the_pilot(run, capsys):
    model = Model("power")
    code, log = run(model, cap="0.5")
    assert code == 2 and not log.exists() and "cap" in capsys.readouterr().err
    assert 0 < model.calls < 80


def test_dry_run_sends_nothing(run, capsys):
    model = Model("power")
    code, log = run(model, "--dry-run")
    out = capsys.readouterr().out
    assert code == 0 and model.calls == 0 and not log.exists()
    assert "questions" in out and '"residuals"' in out


def test_cap_and_a_new_log_are_required(run, tmp_path):
    with pytest.raises(SystemExit):
        main(["--seeds", "1", "--record", str(tmp_path / "r"), "--log", str(tmp_path / "l")])
    (tmp_path / "old.jsonl").write_text("x")
    with pytest.raises(SystemExit):
        run(Model("power"), log="old.jsonl")
    assert (tmp_path / "old.jsonl").read_text() == "x"


def test_a_missing_sign_in_is_explained(run, capsys):
    class NotSignedIn(Model):
        def create(self, **request):
            raise TypeError("Could not resolve authentication method. Expected ...")

    assert run(NotSignedIn())[0] == 2
    assert "sign in" in capsys.readouterr().err


def report_rows(model, rule):
    return [
        {"law": law, "family": f, "seed": s, "noise": 0.0, "round": 2, "right": model,
         "rule_right": rule, "score_right": rule, "advice": [1, 0, 0, 0, 0], "again": None,
         "fitness": [0.5, 0.1, 0.1, 0.1, 0.1]}
        for law, f in BALANCED_DEV.items() for s in SEEDS
    ]


def test_the_verdict_is_about_the_model_only():
    quiet = SimpleNamespace(failed=lambda: 0, spent=lambda: 1.0)
    assert pilot._report(report_rows(1.0, 0.0), quiet)
    assert not pilot._report(report_rows(0.0, 1.0), quiet)


def test_correlation_uses_scores_within_each_snapshot(capsys):
    rows = report_rows(1.0, 0.0)
    for r in rows[::2]:
        r["fitness"] = [0.95, 0.9, 0.9, 0.9, 0.9]  # better in general, with the same leader
    pilot._report(rows, SimpleNamespace(failed=lambda: 0, spent=lambda: 1.0))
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
    assert not pilot._report(rows, SimpleNamespace(failed=lambda: 0, spent=lambda: 1.0))
    assert "decides" in capsys.readouterr().out.strip().splitlines()[-1]
