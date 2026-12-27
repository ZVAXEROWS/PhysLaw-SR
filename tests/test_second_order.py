import json

import numpy as np
import pytest

from physlaw import second_order as so
from physlaw.tasks import BALANCED_TEST


def test_every_method_starts_equal_and_is_measured_at_the_same_times(monkeypatch):
    monkeypatch.setattr(so, "SECONDS", (0.0, 0.02))
    rows = so.race_job("exp_line", 9930, 0.0)
    start = [r for r in rows if r["seconds"] == 0.0]
    assert len(rows) == 6 and len({r["f"] for r in start}) == 1
    assert all(r["steps"] == 0 for r in start) and all(r["steps"] > 0 for r in rows if r["seconds"])


def test_test_laws_are_refused():
    for job in (so.race_job, so.smooth_job):
        with pytest.raises(ValueError, match="test law"):
            job(next(iter(BALANCED_TEST)), 9930, 0.0)


def test_only_the_training_target_changes_in_the_search(monkeypatch):
    seen = {}
    real = so.make_portfolio

    def spy(arm, data, *rest):
        seen[len(seen)] = data
        return real(arm, data, *rest)

    monkeypatch.setattr(so, "make_portfolio", spy)
    rows = [so.search_job("exp_line", 9930, 0.03, arm, 600)[0] for arm in ("raw", "spline")]
    raw, smooth = seen[0], seen[1]
    assert not np.array_equal(raw.train.y, smooth.train.y) and len(raw.train.x) == len(smooth.train.x)
    for part in ("holdout", "validation", "test"):
        np.testing.assert_array_equal(getattr(raw, part).y, getattr(smooth, part).y)
    assert {"recovery", "closeness", "approximation", "recovered"} <= set(rows[0])


def rows_with(gap):
    # the differences are the gap plus noise that is exactly balanced, so gap 0 is really no effect
    return [{"arm": arm, "law": law, "seed": s, "noise": 0.0,
             "v": 10.0 * s + (gap + 0.01 * (-1) ** s if arm == "x" else 0)}
            for law in "abc" for s in range(6) for arm in ("x", "y")]


@pytest.mark.parametrize("gap, lower, expected", [
    (-1, True, "better"), (1, True, "worse"), (0, True, "inconclusive"), (1, False, "better")])
def test_the_word_follows_the_paired_interval(gap, lower, expected):
    text = so.line("n", rows_with(gap), "x", "y", lambda r: r["v"], 0.95, lower)
    assert f"): {expected}" in text


@pytest.mark.parametrize("name", ["race", "smooth", "search", "symmetry"])
def test_commands_run_resume_and_report(name, tmp_path, capsys, monkeypatch):
    monkeypatch.setattr(so, "SECONDS", (0.01, 0.02, 0.03))
    monkeypatch.setattr(so, "BALANCED_DEV", {"exp_line": "exponential", "poly_cubic": "polynomial"})
    monkeypatch.setattr(so, "SYMMETRY_LAWS", {k: so.SYMMETRY_LAWS[k] for k in ("square", "square_line", "logistic")})
    monkeypatch.setattr(so, "calibrate", lambda jobs: {f"{s} {d}": 0.1 for s in ("spline", "network") for d in ("values", "affine", "bend")})
    log = tmp_path / "log.jsonl"
    command = [name, "--seeds", "9930", "--jobs", "4", "--budget", "400", "--log", str(log)]
    assert so.main(command) == 0
    first = capsys.readouterr().out
    assert "VERDICTS" in first and "NO VERDICT" in first
    lines = log.read_text().splitlines()
    log.write_text("\n".join(lines[:-1]) + "\n")  # one job is lost
    assert so.main(command) == 0
    assert len(log.read_text().splitlines()) == len(lines)
    assert json.loads(lines[0])["plan"]["experiment"] == name
