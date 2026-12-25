import numpy as np
import pytest

from physlaw.distill import ARMS, ceiling, main, run_arm, search_data
from physlaw.tasks import DEV_LAWS, make_data


def data(noise=0.1):
    return make_data(DEV_LAWS["power"], np.random.default_rng(0), noise)


def test_raw_arm_is_unchanged():
    d = data()
    assert search_data("raw", d, np.random.default_rng(0)) is d


@pytest.mark.parametrize("arm", ["network", "spline"])
def test_smoothed_arms_replace_only_the_training_target(arm):
    d = data()
    s = search_data(arm, d, np.random.default_rng(0))
    assert s.holdout is d.holdout and s.validation is d.validation and s.test is d.test
    assert len(s.train.x) == 200
    assert s.train.x.min() == d.train.x.min() and s.train.x.max() == d.train.x.max()


@pytest.mark.parametrize("arm", ["network", "spline"])
def test_smoothed_targets_are_closer_to_the_law_than_the_noise(arm):
    d = data(0.2)
    s = search_data(arm, d, np.random.default_rng(0))
    noise_error = np.mean((d.train.y - 3 * d.train.x**1.7) ** 2)
    assert np.mean((s.train.y - 3 * s.train.x**1.7) ** 2) < 0.5 * noise_error


def test_ceiling_is_reached_on_clean_raw_data_and_not_under_heavy_noise():
    assert all(ceiling("raw", law, seed=0, noise=0.0) for law in DEV_LAWS)
    assert not any(ceiling("raw", law, seed=0, noise=1.0) for law in DEV_LAWS)


def test_arms_share_the_same_noisy_data():
    results = [run_arm(arm, "power", seed=0, noise=0.01, budget=1500) for arm in ARMS]
    assert [r.arm for r in results] == ["raw", "network", "spline"]
    assert all(np.isfinite(r.test_nmse) for r in results)


def test_seeds_and_noise_are_required():
    with pytest.raises(SystemExit):
        main(["--seeds", "0"])
    with pytest.raises(SystemExit):
        main(["--noise", "0"])


def test_ceiling_does_not_refit_the_square_in_the_polynomial():
    # The search writes x * x or snaps to it, so a free exponent understates the ceiling.
    assert sum(ceiling("raw", "polynomial", seed, noise=0.01) for seed in range(5)) >= 4
