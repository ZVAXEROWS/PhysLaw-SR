import hashlib
import json
import os

import pytest

from physlaw import baselines, phase4, phase5
from physlaw.families import FAMILIES
from physlaw.phase5 import EDITORS, METHODS, main, run_compare, run_edit
from physlaw.tasks import BALANCED_DEV, BALANCED_TEST
from test_baselines import FakePySR

SMALL = ["--seeds", "1", "--budget", "300", "--jobs", "4"]
EDITS = {f: {"reason": "r", "kind": "wrap", "node": 0, "choice": "N * x"} for f in FAMILIES}


@pytest.fixture
def model(server, monkeypatch):
    monkeypatch.setattr("physlaw.local.MODEL_SHA256", hashlib.sha256(b"weights").hexdigest())
    monkeypatch.setattr("physlaw.llm._pause", lambda s: None)
    return ["--server", server.url, "--model", server.model_path]


@pytest.fixture
def fake_pysr(monkeypatch):
    monkeypatch.setattr(baselines, "_regressor", lambda: FakePySR)
    monkeypatch.setattr(baselines, "_warm", False)
    monkeypatch.setattr(phase5, "_has_pysr", lambda: True)
    FakePySR.made = []
    return FakePySR


def rows_of(log):
    return [r for line in log.read_text().splitlines()[1:] for r in json.loads(line)["rows"]]


def test_without_an_editor_a_run_is_the_softmax_arm():
    row = run_edit("off", "exp_line", 9900, 0.01, 3000)
    same = phase4.run_arm("softmax", "exp_line", 9900, 0.01, 3000, phase4.TUNED["softmax"])
    for key in ("recovered", "expression", "evals_to_recovery", "test_error", "rounds"):
        assert row[key] == same[key]
    assert row["edits"] == [] and row["arm"] == "off"


def test_random_edits_are_repeatable():
    a, b = (run_edit("random", "exp_line", 9900, 0.0, 3000) for _ in range(2))
    assert {k: v for k, v in a.items() if k != "seconds"} \
        == {k: v for k, v in b.items() if k != "seconds"}
    assert len(a["edits"]) == 10


def test_test_laws_need_final():
    law = next(iter(BALANCED_TEST))
    with pytest.raises(ValueError, match="--final"):
        run_edit("off", law, 9900, 0.0, 300)
    with pytest.raises(ValueError, match="--final"):
        run_compare(("physlaw",), law, 9900, 0.0, 300)


def test_edit_command_with_all_editors(server, model, tmp_path, capsys):
    server.replies = [server.answer(text=json.dumps(EDITS))]
    log = tmp_path / "e.jsonl"
    assert main(["edit", *SMALL, *model, "--record", str(tmp_path / "r"), "--log", str(log)]) == 0
    out, rows = capsys.readouterr().out, rows_of(log)
    assert len(rows) == 3 * 10 * 2 and {r["arm"] for r in rows} == set(EDITORS)
    llm = [r for r in rows if r["arm"] == "llm"]
    assert all(r["input_tokens"] == 2000 and r["output_tokens"] == 600 for r in llm)
    assert {e["choice"] for r in llm for e in r["edits"]} == {"N * x"}
    assert all(r["input_tokens"] == 0 for r in rows if r["arm"] != "llm")
    decided = out.split("DECIDES")[1]
    assert "llm - off" in decided and "llm - random" in decided
    assert "editor claim: not shown" in decided and "development laws" in out
    assert main(["report", "--log", str(log)]) == 0 and capsys.readouterr().out == out


def test_edit_command_without_the_model_talks_to_no_server(server, model, tmp_path):
    main(["edit", "--editors", "off", "random", *SMALL, *model, "--log", str(tmp_path / "a")])
    assert not server.sent
    with pytest.raises(SystemExit):
        main(["edit", *SMALL, *model, "--log", str(tmp_path / "b")])


def test_compare_gives_every_method_its_limit(fake_pysr):
    asked = []

    def ask(request, repeat=0):
        asked.append(request)
        return "C * exp(C * x) + C * x"

    ask.ask, ask.tokens = ask, lambda e, repeat=0: (10, 3)
    rows = {r["arm"]: r for r in run_compare(METHODS, "exp_line", 9900, 0.0, 2000, 6, ask)}
    assert list(rows) == list(METHODS)
    _, by_count, by_time = fake_pysr.made
    assert by_count.options["max_evals"] == 2000
    assert by_time.options["timeout_in_seconds"] == rows["physlaw"]["seconds"]
    assert rows["physlaw"]["evaluations"] == 2000
    assert rows["physlaw_few"]["evaluations"] == rows["llmsr"]["evaluations"] < 2000
    assert len(asked) == 6 and rows["llmsr"]["input_tokens"] == 60
    assert rows["llmsr"]["recovered"] and rows["pysr"]["recovered"]
    assert rows["pysr"]["evaluations"] is None and rows["pysr"]["evals_to_recovery"] is None
    json.dumps(list(rows.values()), allow_nan=False)


def test_a_method_that_needs_another_one_brings_it_along(fake_pysr):
    rows = run_compare(("pysr_time",), "exp_line", 9900, 0.0, 300)
    assert [r["arm"] for r in rows] == ["physlaw", "pysr_time"]


def test_an_error_in_one_method_leaves_the_others(fake_pysr, monkeypatch):
    def broken(self, *a, **k):
        raise RuntimeError("julia")

    monkeypatch.setattr(fake_pysr, "fit", broken)
    a, b = run_compare(("physlaw", "pysr"), "exp_line", 9900, 0.0, 300)
    assert a["failed"] is None and b["failed"] == "RuntimeError" and b["undecided"]


def test_compare_command(server, model, fake_pysr, tmp_path, capsys):
    server.replies = [server.answer(text=json.dumps({"formula": "C * exp(C * x) + C * x"}))]
    log = tmp_path / "c.jsonl"
    assert main(["compare", *SMALL, *model, "--answers", "2", "--record", str(tmp_path / "r"),
                 "--log", str(log)]) == 0
    out, rows = capsys.readouterr().out, rows_of(log)
    assert len(rows) == len(METHODS) * 10 * 2 and not any(r["failed"] for r in rows)
    decided = out.split("DECIDES")[1]
    for pair in ("physlaw - pysr ", "physlaw - pysr_time ", "physlaw_few - llmsr "):
        assert pair in decided
    assert main(["report", "--log", str(log)]) == 0 and capsys.readouterr().out == out


def test_missing_pysr_is_said_before_anything_runs(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(phase5, "_has_pysr", lambda: False)
    with pytest.raises(SystemExit):
        main(["compare", "--methods", "pysr", *SMALL, "--log", str(tmp_path / "c")])
    assert "--group baselines" in capsys.readouterr().err and not (tmp_path / "c").exists()


def test_an_outage_stops_the_command(server, model, tmp_path, capsys):
    good = server.answer(text=json.dumps(EDITS))
    server.replies = [*[good] * 9, "hang up"]
    log = tmp_path / "e"
    command = ["edit", "--editors", "off", "llm", *SMALL, *model,
               "--record", str(tmp_path / "r"), "--log", str(log)]
    assert main(command) == 2
    assert "again" in capsys.readouterr().err
    done = log.read_text()
    assert main(["report", "--log", str(log)]) == 2
    server.replies = [good]
    assert main(command) == 0 and log.read_text().startswith(done)
    assert len(rows_of(log)) == 2 * 10 * 2


@pytest.mark.parametrize("damage", [
    lambda r: r[1:], lambda r: r[:-1], lambda r: r + r[-1:], lambda r: [], lambda r: r[:1],
    lambda r: r[:21],  # all of the first editor, nothing of the second
])
def test_report_refuses_an_incomplete_log(tmp_path, damage, capsys):
    log = tmp_path / "e.jsonl"
    main(["edit", "--editors", "off", "random", *SMALL, "--log", str(log)])
    lines = damage(log.read_text().splitlines())
    log.write_text("".join(f"{line}\n" for line in lines))
    capsys.readouterr()
    assert main(["report", "--log", str(log)]) == 2 and not capsys.readouterr().out


def test_defaults_use_development_laws_only(monkeypatch, tmp_path):
    seen = []
    monkeypatch.setattr(phase5.runlog, "run", lambda jobs, *a: seen.extend(jobs))
    monkeypatch.setattr(phase5.runlog, "finished", lambda *a: [])
    monkeypatch.setattr(phase5, "_report", lambda *a: None)
    main(["edit", "--editors", "off", "--seeds", "1", "--log", str(tmp_path / "a")])
    assert {args[2] for _, args in seen} == set(BALANCED_DEV)


OFF = ["edit", "--editors", "off", "random", *SMALL]


def test_a_cut_off_line_is_run_again(tmp_path, capsys):
    whole, cut = tmp_path / "a", tmp_path / "b"
    assert main([*OFF, "--log", str(whole)]) == 0
    out = capsys.readouterr().out
    cut.write_text(whole.read_text()[:-40])
    assert main([*OFF, "--log", str(cut)]) == 0

    def results(log):
        return sorted((r["arm"], r["law"], r["noise"], r["expression"]) for r in rows_of(log))

    assert results(whole) == results(cut) and "DECIDES" in out


def test_a_log_of_another_experiment_is_not_continued(tmp_path):
    log = tmp_path / "a"
    assert main([*OFF, "--log", str(log)]) == 0
    before = log.read_text()
    with pytest.raises(SystemExit):
        main([*OFF, "--budget", "301", "--log", str(log)])
    log2 = tmp_path / "notes"
    log2.write_text("my notes")
    with pytest.raises(SystemExit):
        main([*OFF, "--log", str(log2)])
    assert log.read_text() == before and log2.read_text() == "my notes"


def test_a_dead_process_costs_only_its_own_run(tmp_path, monkeypatch, fake_pysr):
    def dies(data, seed, **limit):
        if abs(data.train.y[0] - target) < 1e-12:
            os._exit(1)
        return baselines.Found(None, None, 0.1)

    target = phase4.data_for("exp_line", 1, 0.0, False).train.y[0]
    monkeypatch.setattr(baselines, "pysr", dies)
    log = tmp_path / "c"
    assert main(["compare", "--methods", "physlaw", "pysr", *SMALL, "--log", str(log)]) == 0
    rows = rows_of(log)
    assert len(rows) == 2 * 10 * 2
    assert {(r["law"], r["noise"], r["arm"], r["failed"]) for r in rows if r["failed"]} == {
        ("exp_line", 0.0, m, "process died") for m in ("physlaw", "pysr")}


def test_the_log_starts_with_its_plan(server, model, fake_pysr, tmp_path):
    server.replies = [server.answer(text=json.dumps({"formula": "C * x"}))]
    log = tmp_path / "c"
    main(["compare", "--methods", "llmsr", *SMALL, *model, "--answers", "2",
          "--record", str(tmp_path / "r"), "--log", str(log)])
    plan = json.loads(log.read_text().splitlines()[0])["plan"]
    assert plan["answers"] == 2 and plan["seeds"] == [1] and plan["laws"] == list(BALANCED_DEV)
    assert plan["model"]["server_build"] == server.build and plan["model"]["thinking"] == 0


def test_llmsr_draws_differ_between_laws_and_noise_levels():
    def draws(law, noise):
        seen = []

        def ask(request, repeat=0):
            seen.append(repeat)
            return "C"

        ask.ask, ask.tokens = ask, lambda e, repeat=0: (0, 0)
        run_compare(("llmsr",), law, 9900, noise, 2000, 8, ask)
        return set(seen)

    a, b, c = draws("exp_line", 0.0), draws("exp_line", 0.01), draws("pow_decay", 0.0)
    assert not (a & b or a & c or b & c) and a == draws("exp_line", 0.0)
