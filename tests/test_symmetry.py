import numpy as np
import pytest

from physlaw import symmetry as sy


@pytest.mark.parametrize("name", sy.SYMMETRY_LAWS)
def test_labels_are_true_up_to_a_constant_and_a_line(name):
    law = sy.SYMMETRY_LAWS[name]
    x = np.linspace(0.01, sy.REACH, 200)
    even, odd = (law.f(x) + law.f(-x)) / 2, (law.f(x) - law.f(-x)) / 2
    even, bare = even - even.mean(), odd - x * (x @ odd) / (x @ x)
    share = bare @ bare / (bare @ bare + even @ even)
    assert {"even": share < 1e-9, "odd": share > 1 - 1e-9, "neither": 0.02 < share < 0.98}[law.parity]
    if law.parity != "neither":
        raw = {"even": np.ptp(odd) > 1e-9, "odd": abs(np.mean(law.f(x) + law.f(-x))) > 1e-9}[law.parity]
        assert raw == law.shifted


@pytest.mark.parametrize("smoother", sy.SMOOTHERS)
def test_a_line_hides_the_parity_from_the_values_but_not_from_the_others(smoother):
    train, stop = sy.sample(sy.SYMMETRY_LAWS["square_line"].f, 1, 0.0)
    share = sy.share_odd(smoother, train, stop, 1)
    assert share["values"] > 0.2 and share["affine"] < 1e-3 and share["bend"] < 1e-2


def test_random_functions_have_the_parity_they_claim():
    x = np.linspace(0.01, sy.REACH, 200)
    for seed in range(30):
        f, parity = sy.random_function(seed)
        even, odd = (f(x) + f(-x)) / 2, (f(x) - f(-x)) / 2
        even, odd = even - even.mean(), odd - x * (x @ odd) / (x @ x)
        share = odd @ odd / (odd @ odd + even @ even)
        assert (share < 1e-9) == (parity == "even") and (share > 1 - 1e-9) == (parity == "odd")


def test_calibration_never_sees_a_named_law(monkeypatch):
    monkeypatch.setattr(sy, "SYMMETRY_LAWS", None)
    cuts = sy.calibrate(1, count=9)
    assert set(cuts) == {f"{s} {d}" for s in sy.SMOOTHERS for d in sy.DETECTORS}
    assert all(0 < c <= 0.5 for c in cuts.values())
