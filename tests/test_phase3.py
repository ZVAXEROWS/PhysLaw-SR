import json

import numpy as np
import pytest

from physlaw.gate import RunResult
from physlaw.phase3 import (
    NOISE_LEVELS,
    POOLED,
    REPORTED,
    gate_passes,
    main,
    own_gate_passes,
    pooled_difference,
    run_arm,
)
from physlaw.portfolio import Portfolio


def test_gate_needs_the_whole_interval_above_zero():
    assert gate_passes((0.1, 0.01, 0.2))
    assert not gate_passes((0.1, 0.0, 0.2))
    assert not gate_passes((0.1, -0.01, 0.2))


def results(recovered, seeds=(1, 2)):
    return {
        (arm, law, seed, noise): RunResult(law, seed, recovered(arm, law, seed, noise), None, "")
        for arm in ("uniform", "oracle")
        for law in (*POOLED, *REPORTED)
        for seed in seeds
        for noise in NOISE_LEVELS
    }


def test_hill_is_reported_but_not_pooled():
    r = results(lambda arm, law, seed, noise: arm == "oracle" and law == "hill")
    pairs = pooled_difference(r, "oracle", [1, 2])
    assert set(pairs) == set(POOLED) and not np.any(list(pairs.values()))


def test_noise_levels_are_averaged_per_seed():
    def recovered(arm, law, seed, noise):
        return arm == "oracle" and law == "gaussian" and (noise == 0 or seed == 2)

    pairs = pooled_difference(results(recovered), "oracle", [1, 2])
    assert pairs["gaussian"] == [0.5, 1.0]
    assert pairs["power_log"] == [0.0, 0.0]


def test_command_runs_every_arm(capsys, tmp_path):
    log = tmp_path / "runs.jsonl"
    code = main(f"--seeds 1 --budget 600 --tau 1 --jobs 2 --log {log}".split())
    out = capsys.readouterr().out
    assert out.count(" seed 1 ") == 3 * 5 * 2
    assert code == (0 if out.strip().endswith("PASS") else 1)
    lines = [json.loads(line) for line in log.read_text().splitlines()]
    assert len(lines) == 30
    assert {row["arm"] for row in lines} == {"uniform", "softmax", "oracle"}
    assert all(len(row["rounds"]) == 10 for row in lines)
    favored = [r for r in lines if r["arm"] == "oracle" and r["law"] == "power_log"]
    assert favored[0]["rounds"][0]["weights"] == pytest.approx([0.04, 0.04, 0.84, 0.04, 0.04])


def test_one_arm_alone_skips_the_gate(capsys):
    assert main("--seeds 1 --budget 300 --tau 1 --jobs 2 --arms softmax".split()) == 0
    out = capsys.readouterr().out
    assert "PASS" not in out and "FAIL" not in out and "softmax" in out


def test_softmax_needs_a_temperature():
    with pytest.raises(SystemExit):
        main("--seeds 1 --arms softmax".split())


@pytest.mark.parametrize("bad", ["--jobs 0", "--budget 0", "--seeds -1", ""])
def test_an_existing_log_is_never_erased(bad, tmp_path, capsys):
    log = tmp_path / "runs.jsonl"
    log.write_text("earlier result\n")
    with pytest.raises(SystemExit) as stop:
        main(f"--seeds 1 --budget 300 --tau 1 --jobs 2 --log {log} {bad}".split())
    assert stop.value.code == 2 and "usage" in capsys.readouterr().err
    assert log.read_text() == "earlier result\n"


def test_shares_describe_the_pooled_laws_only(capsys):
    main("--seeds 1 --budget 2000 --tau 1 --jobs 2 --arms oracle".split())
    line = next(s for s in capsys.readouterr().out.splitlines() if s.startswith("oracle: pooled laws"))
    logistic = int(line.rsplit("logistic ", 1)[1].rstrip("%"))
    assert logistic < 12  # about 4%; Hill, where the oracle favors logistic, would add 16


def test_own_gate_needs_both_intervals_above_zero():
    yes, no, edge = (0.1, 0.01, 0.2), (0.1, -0.01, 0.2), (0.1, 0.0, 0.2)
    assert own_gate_passes(yes, yes)
    for pair in ((yes, no), (no, yes), (no, no), (yes, edge), (edge, yes)):
        assert not own_gate_passes(*pair)


def test_pooled_difference_uses_the_given_baseline():
    r = {
        (arm, law, 1, noise): RunResult(law, 1, arm != "uniform", None, "")
        for arm in ("uniform", "uniform_own", "oracle_own")
        for law in POOLED
        for noise in NOISE_LEVELS
    }
    assert pooled_difference(r, "oracle_own", [1])["gaussian"] == [1.0]
    assert pooled_difference(r, "oracle_own", [1], "uniform_own")["gaussian"] == [0.0]


OWN = "--seeds 1 --budget 600 --jobs 2 --arms uniform uniform_own oracle_own"


def test_own_arms_run(capsys):
    code = main(OWN.split())
    out = capsys.readouterr().out
    assert out.count(" seed 1 ") == 3 * 5 * 2
    for line in ("oracle_own - uniform =", "oracle_own - uniform_own =", "uniform_own - uniform ="):
        assert out.count(line) == 1
    assert code == (0 if out.strip().endswith("PASS") else 1)
    assert out.count("PASS") + out.count("FAIL") == 1


def test_default_command_is_unchanged(capsys):
    main("--seeds 1 --budget 300 --tau 1 --jobs 2".split())
    out = capsys.readouterr().out
    assert "own" not in out and "oracle - uniform =" in out


@pytest.mark.parametrize("arm, own", [("uniform", False), ("oracle_own", True)])
def test_only_own_arms_use_own_operators(arm, own, monkeypatch):
    seen = []

    class Spy(Portfolio):
        def __init__(self, *args, **kwargs):
            seen.append(kwargs.get("own_operators", False))
            super().__init__(*args, **kwargs)

    monkeypatch.setattr("physlaw.phase3.Portfolio", Spy)
    _, log = run_arm(arm, "power_log", 1, 0.0, 300, None)
    assert seen == [own]
    assert log[0].weights[2] == pytest.approx(0.84 if own else 0.2)


def test_own_and_first_gate_cannot_be_mixed():
    with pytest.raises(SystemExit):
        main("--seeds 1 --arms uniform oracle uniform_own oracle_own".split())


def test_rounding_cannot_turn_a_zero_bound_into_a_pass():
    yes, zero = (0.1, 0.003, 0.2), (0.066, 3.4e-18, 0.128)
    assert not gate_passes(zero)
    assert not own_gate_passes(zero, yes) and not own_gate_passes(yes, zero)
    assert own_gate_passes(yes, yes)
