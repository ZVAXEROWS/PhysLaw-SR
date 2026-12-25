import pytest

from physlaw import gate
from physlaw.gate import RunResult, gate_passes, main, run_one
from physlaw.recovery import Undecided
from physlaw.tasks import DEV_LAWS


def r(law, seed, ok):
    return RunResult(law, seed, ok, 10 if ok else None, "x")


def test_gate_needs_majority_for_every_law():
    good = [r(law, s, s < 2) for law in DEV_LAWS for s in range(3)]
    assert gate_passes(good)
    assert not gate_passes([r("power", 0, True)])  # other laws missing
    assert not gate_passes([r(x.law, x.seed, x.recovered and x.law != "logistic") for x in good])


def test_half_is_not_a_majority():
    assert not gate_passes([r(law, s, s == 0) for law in DEV_LAWS for s in range(2)])


def test_seeds_are_required():
    with pytest.raises(SystemExit):
        main([])


def test_run_one_is_consistent():
    res = run_one("power", seed=0, budget=3000)
    assert res.recovered == (res.evals_to_recovery is not None)


def test_budget_too_small_for_any_candidate():
    res = run_one("power", seed=0, budget=1)
    assert not res.recovered and res.evals_to_recovery is None


def test_main_exit_code_is_failure_when_laws_are_missed(capsys):
    assert main(["--seeds", "0", "--budget", "1", "--jobs", "1"]) == 1
    assert "FAIL" in capsys.readouterr().out


def test_undecided_run_is_reported_and_not_recovered(monkeypatch):
    def undecided(*_):
        raise Undecided("too slow")

    monkeypatch.setattr(gate, "is_recovered", undecided)
    res = run_one("power", seed=0, budget=2000)
    assert res.undecided and not res.recovered and res.evals_to_recovery is None
