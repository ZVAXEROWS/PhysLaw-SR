import json

import numpy as np
import pytest

from physlaw.balance import SPLITS, balance_passes, best_constant, differences, main
from physlaw.families import FAMILIES
from physlaw.gate import RunResult

LAWS = {"exp_line": "exponential", "pow_two": "power"}
SEEDS = [1, 2]
NOISE = (0.0, 0.01)


def table(recovered):
    return {
        (split, law, seed, noise): RunResult(
            law, seed, bool(recovered(split, law, seed, noise)), None, ""
        )
        for split in SPLITS
        for law in LAWS
        for seed in SEEDS
        for noise in NOISE
    }


def test_splits_are_todays_uniform_and_every_family():
    assert SPLITS == ("uniform", *FAMILIES)


def test_best_constant_counts_every_law_and_noise_level():
    wins = {("power", "exp_line", 0.01), ("power", "pow_two", 0.0), ("exponential", "exp_line", 0.0)}
    assert best_constant(table(lambda s, law, seed, n: (s, law, n) in wins)) == "power"


def test_best_constant_is_never_the_uniform_split():
    assert best_constant(table(lambda s, *_: s in ("uniform", "logistic"))) == "logistic"


def test_differences_use_the_matching_family_as_the_oracle():
    r = table(lambda s, law, seed, n: s == LAWS[law])
    assert differences(r, LAWS, SEEDS, "uniform") == {"exp_line": [1, 1], "pow_two": [1, 1]}
    assert differences(r, LAWS, SEEDS, "power") == {"exp_line": [1, 1], "pow_two": [0, 0]}


def test_differences_average_the_noise_levels_for_each_seed():
    r = table(lambda s, law, seed, n: s == LAWS[law] and n == 0.0 and seed == 1)
    assert differences(r, LAWS, SEEDS, "uniform")["pow_two"] == [0.5, 0.0]


@pytest.mark.parametrize("low", [0.0, 3e-18, -0.01])
def test_gate_needs_both_intervals_above_zero(low):
    good, bad = (0.1, 0.02, 0.2), (0.1, low, 0.2)
    assert balance_passes(good, good)
    assert not balance_passes(good, bad)
    assert not balance_passes(bad, good)


def test_command_writes_every_run_and_refuses_an_existing_log(tmp_path, capsys):
    log = tmp_path / "runs.jsonl"
    args = ["--seeds", "1", "--budget", "300", "--jobs", "8", "--log", str(log)]
    code = main(args)
    out = capsys.readouterr().out
    rows = [json.loads(line) for line in log.read_text().splitlines()]
    laws = {r["law"] for r in rows}
    assert len(laws) == 10 and len(rows) == 6 * 10 * 2
    assert {r["split"] for r in rows} == set(SPLITS)
    assert out.strip().splitlines()[-1] == ("PASS" if code == 0 else "FAIL")
    before = log.read_text()
    with pytest.raises(SystemExit):
        main(args)
    assert log.read_text() == before
