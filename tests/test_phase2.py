import numpy as np
import pytest

from physlaw.gate import run_one
from physlaw.phase2 import ARMS, gate_passes, main, paired_interval, run_arm


def test_phase1_arm_is_exactly_phase_1():
    assert run_arm("phase1", "power", 0, 0.0, 3000) == run_one("power", 0, 3000)


def test_all_arms_run():
    for arm in ARMS:
        assert run_arm(arm, "exponential", 0, 0.01, 2000).law == "exponential"


def test_interval_covers_the_mean_and_weights_laws_equally():
    mean, low, high = paired_interval({"a": [1.0] * 9, "b": [0.0]}, np.random.default_rng(0))
    assert mean == pytest.approx(0.5) and low <= mean <= high


def test_gate_rule():
    assert gate_passes((-0.7, -1.2, -0.1), (0.0, -0.1, 0.1))   # faster
    assert gate_passes((0.0, -0.3, 0.3), (0.2, 0.05, 0.4))     # better under noise
    assert not gate_passes((-0.7, -1.5, 0.1), (0.1, -0.1, 0.3))
    assert not gate_passes((0.5, 0.1, 0.9), (-0.2, -0.4, -0.1))


def test_seeds_are_required():
    with pytest.raises(SystemExit):
        main([])


def test_hard_laws_run_with_chosen_arms(capsys):
    main("--seeds 1 --budget 400 --jobs 2 --laws hard --arms phase1 both".split())
    out = capsys.readouterr().out
    assert "two_exponentials" in out and "polynomial" not in out
    assert "operators " not in out and out.count(" seed 1 ") == 2 * 6 * 2


def test_both_compared_arms_are_required():
    with pytest.raises(SystemExit):
        main("--seeds 1 --arms phase1 operators".split())
