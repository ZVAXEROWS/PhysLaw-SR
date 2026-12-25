import numpy as np
import pytest

from physlaw.portfolio import Portfolio
from physlaw.screen import assign, ceiling, keep, main, run_split
from physlaw.tasks import LAWS, USED, make_data

GOOD = dict(recognized=True, ceiling=4, round_one=2, equal=6, favored=2)


def test_keep_accepts_every_limit():
    assert keep(**GOOD)


@pytest.mark.parametrize(
    "change",
    [{"recognized": False}, {"ceiling": 3}, {"round_one": 3}, {"equal": 7}, {"favored": 1}],
)
def test_keep_rejects_one_past_each_limit(change):
    assert not keep(**(GOOD | change))


def test_assign_takes_the_first_two_then_the_next_two():
    kept = {"power": ["a", "b", "c", "d", "e"], "logistic": ["p", "q", "r", "s"]}
    assert assign(kept) == (
        {"power": ["a", "b"], "logistic": ["p", "q"]},
        {"power": ["c", "d"], "logistic": ["r", "s"]},
    )


def test_assign_never_tests_on_a_used_law():
    names = ["exp_two_rates", "exp_line", "exp_bell", "exp_square", "exp_times_x"]
    development, test = assign({"exponential": names})
    assert development == {"exponential": ["exp_two_rates", "exp_line"]}
    assert test == {"exponential": ["exp_square", "exp_times_x"]}
    assert not USED & set(test["exponential"])


def test_assign_stops_when_a_family_is_short():
    with pytest.raises(ValueError, match="power"):
        assign({"power": ["a", "b", "c"]})
    with pytest.raises(ValueError, match="exponential"):  # four laws, but one test law
        assign({"exponential": ["exp_two_rates", "exp_line", "exp_bell", "exp_square"]})


def test_ceiling_tells_recoverable_constants_from_hopeless_ones():
    assert ceiling("power", seed=0, noise=0.0)
    assert not any(ceiling("poly_cubic", seed=s, noise=0.5) for s in range(3))


def test_run_split_favors_the_named_family_with_own_operators():
    result, log = run_split("exp_line", "power", seed=0, noise=0.01, budget=3000)
    assert result.law == "exp_line" and result.seed == 0
    np.testing.assert_allclose(log[0].weights, [0.04, 0.84, 0.04, 0.04, 0.04])


@pytest.mark.parametrize("split, own", [("uniform", False), ("uniform_own", True)])
def test_run_split_equal_arms(split, own):
    result, log = run_split("exp_line", split, seed=0, noise=0.0, budget=3000)
    data = make_data(LAWS["exp_line"], np.random.default_rng([0, 0]), 0.0)
    p = Portfolio(data, 3000, 0, lambda f: np.full(5, 0.2), own_operators=own)
    p.run()
    assert log == p.log


def test_run_split_rejects_an_unknown_split():
    with pytest.raises(ValueError):
        run_split("exp_line", "expnential", seed=0, noise=0.0, budget=3000)


SEEDS = ["--seeds", *map(str, range(9900, 9908))]


def test_command_screens_only_the_named_laws_and_puts_them_after_the_kept_ones(capsys):
    args = [*SEEDS, "--budget", "300", "--jobs", "8"]
    code = main([*args, "--laws", "pow_minus_line", "--kept", "pow_decay", "pow_inverse_line"])
    out = capsys.readouterr().out
    screened = [line.split()[0] for line in out.splitlines()[1:] if line.endswith(("keep", "drop"))]
    assert screened == ["pow_minus_line"]
    assert "power: 2 kept: pow_inverse_line, pow_decay" in out  # candidate order
    assert code == 1 and "STOP" in out


@pytest.mark.parametrize(
    "names",
    [["--laws", "nonsense"], ["--kept", "nonsense"], ["--laws", "pow_two", "--kept", "pow_two"]],
)
def test_command_rejects_unknown_or_repeated_laws(names):
    with pytest.raises(SystemExit):
        main([*SEEDS, "--budget", "300", *names])
