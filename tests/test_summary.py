import re
import xml.etree.ElementTree as ET
from pathlib import Path

import pytest

from physlaw import summary

ROOT = Path(__file__).parent.parent


def test_counts_come_from_the_saved_logs():
    known, real = summary.counts(ROOT / "results")
    assert known == {"uniform": (99, 320), "favored": (196, 320)}
    assert real == {"uniform": (342, 1400), "uniform_own": (403, 1400),
                    "softmax": (438, 1400), "rule": (423, 1400)}


@pytest.mark.parametrize("dark", [False, True])
def test_every_bar_is_labeled_and_on_one_scale(dark):
    svg = summary.chart(*summary.counts(ROOT / "results"), dark=dark)
    ET.fromstring(svg)
    for share in ("31%", "61%", "24%", "29%", "31%", "30%"):
        assert share in svg
    widths = [float(w) for w in re.findall(r'class="bar" [^>]*?width="([\d.]+)"', svg)]
    shares = [99 / 320, 196 / 320, 342 / 1400, 403 / 1400, 438 / 1400, 423 / 1400]
    assert len(widths) == 6
    assert [w / widths[0] for w in widths] == pytest.approx([s / shares[0] for s in shares], abs=0.01)


def test_the_pictures_in_the_repository_are_current(tmp_path):
    summary.main(["--results", str(ROOT / "results"), "--out", str(tmp_path)])
    for name in ("summary-light.svg", "summary-dark.svg"):
        assert (tmp_path / name).read_text() == (ROOT / "docs" / name).read_text()
