"""Plots as SVG text, without a plotting package. The numbers behind them are in the CSV files."""

import math
from html import escape

import numpy as np

INK, MUTED, GRID, SURFACE = "#191919", "#666666", "#e4e4e4", "#ffffff"
TRUTH, ORIGINAL, NETWORK = "#b8b8b8", "#257de0", "#f47230"
LEFT, RIGHT, TOP, BOTTOM = 72, 24, 74, 48

Series = tuple[str, np.ndarray, str, float]  # name, values, color, line width


def lines(
    title: str, x: np.ndarray, series: list[Series], y_label: str, log: bool = False,
    limits: tuple[float, float] | None = None, mark: tuple[float, str] | None = None,
) -> str:
    """Lines over x. With `log`, values below 1e-12 lie on the edge, marked ≤."""
    width, height = 760, 420
    known = np.concatenate([v[np.isfinite(v)] for _, v, _, _ in series])
    if log:
        top = math.ceil(math.log10(max(known.max(initial=0), 1e-12)) + 1e-9)
        lowest = np.log10(np.maximum(known, 1e-12)).min(initial=top - 1)
        low, high = math.floor(lowest), top
        ticks = list(range(low, high + 1, max(1, (high - low) // 5)))
        edge = "≤" if known.min(initial=1) < 1e-12 else ""
    else:
        low, high = limits or (known.min(initial=0), known.max(initial=1))
        pad = 0.05 * (high - low or 1)
        low, high = low - pad, high + pad
        ticks = _ticks(low, high)
    to_x = _scale(x[0], x[-1], LEFT, width - RIGHT)
    to_y = _scale(low, high, height - BOTTOM, TOP)
    out = [_text(16, 26, title, INK, 15, weight=600)]
    for t in ticks:
        out += _grid_y(to_y(t), width, f"{edge if t == low else ''}1e{t}" if log else f"{t:g}")
    for t in _ticks(x[0], x[-1]):
        out.append(_text(to_x(t), height - BOTTOM + 18, f"{t:g}", MUTED, 12, "middle"))
    out += [_text(width - RIGHT, height - 10, "x", MUTED, 12, "end"),
            _text(16, TOP - 10, y_label, MUTED, 12)]
    if mark:
        at = to_x(mark[0])
        out.append(f'<line x1="{at:.1f}" y1="{TOP}" x2="{at:.1f}" y2="{height - BOTTOM}" '
                   f'stroke="{MUTED}" stroke-width="1.5" stroke-dasharray="6 4"/>')
        out.append(_text(at + 6, TOP + 12, mark[1], MUTED, 12))
    for _, values, color, line in series:
        with np.errstate(all="ignore"):
            shown = np.log10(np.maximum(values, 1e-300)) if log else values
        shown = np.where(np.isfinite(values), shown, np.nan)
        if log:
            shown = np.clip(shown, low, high)
        for path in _paths(x, shown, low, high, to_x, to_y):
            out.append(f'<path d="{path}" fill="none" stroke="{color}" stroke-width="{line}" '
                       'stroke-linejoin="round" stroke-linecap="round"/>')
    out += _legend([(name, color) for name, _, color, _ in series], 46)
    return _page(width, height, title, out)


def dots(
    title: str, rows: list[str], panels: list[tuple[str, list[tuple[str, list[float | None], str]]]]
) -> str:
    """One row per name, one panel per measure, values on a log axis."""
    step, name_width, panel = 32, 160, 300
    width = name_width + len(panels) * panel + RIGHT
    height = TOP + 24 + step * len(rows) + BOTTOM
    known = [v for _, series in panels for _, values, _ in series for v in values if v]
    low = math.floor(math.log10(min(known, default=0.1)))
    high = max(low + 1, math.ceil(math.log10(max(known, default=1))))
    bottom = TOP + 24 + step * len(rows)
    out = [_text(16, 26, title, INK, 15, weight=600)]
    for i, row in enumerate(rows):
        out.append(_text(16, TOP + 24 + step * (i + 0.5) + 4, row, INK, 12))
    for p, (label, series) in enumerate(panels):
        left = name_width + p * panel
        to_x = _scale(low, high, left, left + panel - 50)
        out.append(_text(left, TOP + 10, label, INK, 12, weight=600))
        for t in range(low, high + 1, max(1, (high - low) // 4)):
            out.append(f'<line x1="{to_x(t):.1f}" y1="{TOP + 24}" x2="{to_x(t):.1f}" '
                       f'y2="{bottom}" stroke="{GRID}"/>')
            out.append(_text(to_x(t), bottom + 18, f"1e{t}", MUTED, 12, "middle"))
        for s, (name, values, color) in enumerate(series):
            shift = 9 * (s - (len(series) - 1) / 2)  # equal values must not hide each other
            for i, v in enumerate(values):
                y = TOP + 24 + step * (i + 0.5) + shift
                if v is None:
                    out.append(_text(left, y + 4, f"{name}: no value", MUTED, 10))
                    continue
                at = to_x(math.log10(max(v, 10.0**low)))
                out.append(
                    f'<circle cx="{at:.1f}" cy="{y:.1f}" r="5" '
                    f'fill="{color}" stroke="{SURFACE}" stroke-width="2">'
                    f"<title>{escape(f'{rows[i]}, {name}: {label} {v:.3g}')}</title></circle>")
    out += _legend([(name, color) for name, _, color in panels[0][1]], 46)
    return _page(width, height, title, out)


def _scale(a: float, b: float, start: float, end: float):
    return lambda v: start + (v - a) / ((b - a) or 1) * (end - start)


def _ticks(low: float, high: float) -> list[float]:
    raw = (high - low) / 5 or 1
    size = 10 ** math.floor(math.log10(raw))
    step = next(m * size for m in (1, 2, 2.5, 5, 10) if m * size >= raw * 0.999)
    return [round(i * step, 12) for i in range(math.ceil(low / step), math.floor(high / step) + 1)]


def _paths(x, y, low, high, to_x, to_y) -> list[str]:
    """Pieces of the line inside the plot. It is cut where a value is missing or outside."""
    pieces, piece = [], []
    for a, b in zip(x, y):
        if np.isfinite(b) and low <= b <= high:
            piece.append(f"{to_x(a):.1f},{to_y(b):.1f}")
        elif piece:
            pieces.append(piece)
            piece = []
    pieces.append(piece)
    return ["M" + "L".join(p) for p in pieces if p]


def _grid_y(at: float, width: int, label: str) -> list[str]:
    return [f'<line x1="{LEFT}" y1="{at:.1f}" x2="{width - RIGHT}" y2="{at:.1f}" stroke="{GRID}"/>',
            _text(LEFT - 8, at + 4, label, MUTED, 12, "end")]


def _legend(entries: list[tuple[str, str]], y: int) -> list[str]:
    out, x = [], 16
    for name, color in entries:
        out.append(f'<rect x="{x}" y="{y - 9}" width="16" height="6" rx="3" fill="{color}"/>')
        out.append(_text(x + 22, y - 1, name, INK, 12))
        x += 44 + 7 * len(name)
    return out


def _text(x, y, text, color, size, anchor="start", weight=400) -> str:
    return (f'<text x="{x:.1f}" y="{y:.1f}" fill="{color}" font-size="{size}" '
            f'text-anchor="{anchor}" font-weight="{weight}">{escape(text)}</text>')


def _page(width: int, height: int, title: str, parts: list[str]) -> str:
    return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" '
            f'width="{width}" height="{height}" role="img" font-family="system-ui, sans-serif">'
            f"<title>{escape(title)}</title>"
            f'<rect width="{width}" height="{height}" fill="{SURFACE}"/>{"".join(parts)}</svg>\n')
