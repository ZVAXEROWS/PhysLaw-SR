"""The chart in the README, drawn from the saved logs."""

import argparse
import json
from collections import Counter
from pathlib import Path

from physlaw.plots import _text
from physlaw.tasks import BALANCED_DEV, BALANCED_TEST

Counts = dict[str, tuple[int, int]]  # name: recovered, runs

TITLE = "Knowing the right hypothesis would nearly double the laws found"
NOTE = "Bars: share of runs that found the true law. The groups use different laws: compare within a group."
KNOWN = {"uniform": "Equal split", "favored": "Right hypothesis favored"}
REAL = {"uniform": "Equal split", "uniform_own": "Equal split, own operators",
        "softmax": "Follow the scores", "rule": "Scores plus a fixed rule"}


def counts(results: Path) -> tuple[Counts, Counts]:
    """With the right hypothesis given (development laws), and in the final test (test laws)."""
    known = []
    for r in _rows(results / "phase-4-balance.jsonl"):
        if r["split"] == "uniform":
            known.append(("uniform", r["recovered"]))
        elif r["split"] == BALANCED_DEV[r["law"]]:
            known.append(("favored", r["recovered"]))
    real = [(r["arm"], r["recovered"]) for r in _rows(results / "phase-4-final.jsonl")
            if r["law"] in BALANCED_TEST]  # one more law ran that belongs to no hypothesis
    return _count(known, KNOWN), _count(real, REAL)


def chart(known: Counts, real: Counts, dark: bool = False) -> str:
    surface, ink, muted, plain, strong = (
        ("#191919", "#efefef", "#9c9c9c", "#6f6f6f", "#338ced") if dark
        else ("#ffffff", "#191919", "#666666", "#a3a3a3", "#257de0")
    )
    width, left, full = 760, 220, 600  # full: the length of 100%
    out, y = [_text(16, 28, TITLE, ink, 16, weight=600)], 62
    for heading, laws, names, values in (
        ("If the right hypothesis were known", "10 development laws", KNOWN, known),
        ("What the tested methods reach", "10 test laws", REAL, real),
    ):
        runs = next(iter(values.values()))[1]
        out.append(_text(16, y, heading, ink, 13, weight=600))
        out.append(_text(width - 16, y, f"{laws}, {runs:,} runs per row", muted, 12, "end"))
        y += 14
        for name, (found, n) in values.items():
            color = plain if name.startswith("uniform") else strong
            length = full * found / n
            out.append(_text(left - 12, y + 15, names[name], ink, 13, "end"))
            out.append(f'<rect class="bar" x="{left}" y="{y}" width="{length:.1f}" height="20" '
                       f'rx="3" fill="{color}"/>')
            out.append(_text(left + length + 8, y + 15, f"{found / n:.0%}", ink, 13, weight=600))
            y += 28
        y += 26
    out.append(_text(16, y - 4, NOTE, muted, 12))
    height = y + 12
    return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" '
            f'width="{width}" height="{height}" role="img" font-family="system-ui, sans-serif">'
            f"<title>{TITLE}</title>"
            f'<rect width="{width}" height="{height}" fill="{surface}"/>{"".join(out)}</svg>\n')


def _rows(path: Path) -> list[dict]:
    with open(path) as f:
        return [json.loads(line) for line in f]


def _count(runs: list[tuple[str, bool]], names: dict[str, str]) -> Counts:
    total = Counter(name for name, _ in runs)
    found = Counter(name for name, recovered in runs if recovered)
    return {name: (found[name], total[name]) for name in names}


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="python -m physlaw.summary", description=__doc__)
    parser.add_argument("--results", type=Path, default=Path("results"))
    parser.add_argument("--out", type=Path, default=Path("docs"))
    args = parser.parse_args(argv)
    known, real = counts(args.results)
    for name, dark in (("light", False), ("dark", True)):
        (args.out / f"summary-{name}.svg").write_text(chart(known, real, dark))


if __name__ == "__main__":
    main()
