import re
import xml.etree.ElementTree as ET

import numpy as np

from physlaw import plots


def test_equal_values_do_not_hide_each_other():
    svg = plots.dots("t", ["a law"], [("MAE", [("one", [0.1], "#111111"), ("two", [0.1], "#222222")])])
    heights = re.findall(r'<circle cx="[\d.]+" cy="([\d.]+)"', svg)
    assert len(heights) == 2 and abs(float(heights[0]) - float(heights[1])) >= 8


def test_a_missing_value_is_written_out():
    svg = plots.dots("t", ["a", "b"], [("MAE", [("one", [0.1, None], "#111111")])])
    assert svg.count("<circle") == 1 and "one: no value" in svg


def test_lines_leave_a_gap_where_a_value_is_missing_and_stay_inside():
    x = np.linspace(0, 1, 9)
    y = np.array([0, 1, 2, np.nan, 2, 1, 1e9, 1, 0])
    svg = plots.lines("a < b", x, [("s", y, "#123456", 2)], "y", limits=(0, 2))
    ET.fromstring(svg)
    assert svg.count('stroke="#123456"') == 3 and "a &lt; b" in svg


def test_nothing_to_draw_is_still_a_valid_picture():
    x, none = np.linspace(0, 1, 5), np.full(5, np.nan)
    for log in (False, True):
        ET.fromstring(plots.lines("t", x, [("s", none, "#123456", 2)], "y", log=log))
    ET.fromstring(plots.lines("t", x, [("s", np.zeros(5), "#123456", 2)], "y", log=True))
    ET.fromstring(plots.dots("t", ["a"], [("MAE", [("one", [None], "#111111")])]))
    ET.fromstring(plots.dots("t", ["a"], [("MAE", [("one", [0.0], "#111111")])]))


def test_a_small_error_keeps_its_place_next_to_an_exploding_one():
    x = np.linspace(0, 1, 5)
    series = [("good", np.full(5, 0.1), "#111111", 2), ("bad", np.full(5, 1e20), "#222222", 2)]
    svg = plots.lines("t", x, series, "e", log=True)
    good, bad = (float(re.search(rf'M[\d.]+,([\d.]+)[^"]*" fill="none" stroke="{c}"', svg)[1])
                 for c in ("#111111", "#222222"))
    tick = {t: float(y) for y, t in re.findall(r'y="([\d.]+)"[^>]*>(?:≤)?1e(-?\d+)<', svg)}
    (t1, y1), (t2, y2) = list(tick.items())[:2]
    per = (y2 - 4 - (y1 - 4)) / (int(t2) - int(t1))
    assert abs((good - (y1 - 4)) / per - (-1 - int(t1))) < 0.05
    assert abs((bad - (y1 - 4)) / per - (20 - int(t1))) < 0.05


def test_values_below_the_axis_are_marked():
    x = np.linspace(0, 1, 5)
    svg = plots.lines("t", x, [("s", np.array([0, 1e-15, 1, 1, 1]), "#111111", 2)], "e", log=True)
    assert "≤1e-12" in svg
