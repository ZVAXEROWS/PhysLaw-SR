"""Draws the figures of the paper from the saved logs. Needs matplotlib, which the project itself does not.

python docs/paper/figures.py
"""

import json
import re
from pathlib import Path

import matplotlib

matplotlib.use("svg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

HERE = Path(__file__).parent
RESULTS = HERE.parents[1] / "results"
BLUE, ORANGE, AQUA, INK, MUTED, GRID = "#257de0", "#f47230", "#00b894", "#191919", "#666666", "#e4e4e4"
plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Liberation Sans", "DejaVu Sans"], "font.size": 8.5,
    "axes.edgecolor": "#b5b5b5", "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.spines.top": False, "axes.spines.right": False, "axes.titlesize": 9, "axes.titleweight": "bold",
    "axes.titlelocation": "left", "svg.hashsalt": "physlaw", "legend.frameon": False,
})


def lines(path):
    with open(RESULTS / path) as f:
        return [json.loads(line) for line in f]


def rows(path):
    return [r for line in lines(path)[1:] for r in line["rows"]]


def save(fig, name):
    fig.savefig(HERE / f"{name}.svg", bbox_inches="tight", pad_inches=0.03, metadata={"Date": None})
    plt.close(fig)


def race():
    log, times = rows("second-order/race.jsonl"), (0.05, 0.2, 1.0)
    styles = {"adam": ("Adam", ORANGE, "s"), "gauss_newton": ("Gauss-Newton", BLUE, "o"), "newton": ("Newton", AQUA, "^")}
    fig, axes = plt.subplots(1, 2, figsize=(6.3, 2.35), sharey=True)
    for ax, noise, title in zip(axes, (0.0, 0.01), ("Clean data", "1% noise")):
        for method, (label, color, mark) in styles.items():
            y = [10 ** np.median([r["f"] for r in log if (r["arm"], r["noise"], r["seconds"]) == (method, noise, t)])
                 for t in times]
            ax.plot(times, y, color=color, marker=mark, lw=1.8, ms=5.5, ls="--" if method == "newton" else "-", mec="white", mew=0.8, label=label)
            print("race", noise, method, [f"{v:.2g}" for v in y])
        ax.set(xscale="log", yscale="log", title=title, xlabel="processor time, seconds")
        ax.set_xticks(times, [f"{t:g}" for t in times])
        ax.minorticks_off()
        ax.grid(axis="y", color=GRID, lw=0.7)
        ax.set_axisbelow(True)
    axes[0].set_ylabel("median error (NRMSE)")
    axes[1].legend(loc="lower left")
    save(fig, "race")


NUMBER = r"([+-]\d+\.\d+)"


def published(path, start):
    """Mean and interval of a verdict line of a saved report, in percentage points."""
    # only a line that starts with it: some reports repeat the comparison for groups of laws
    text, = (l for l in (RESULTS / path).read_text().splitlines() if l.strip().startswith(start))
    found = re.search(rf"= {NUMBER} \((\S+)% interval {NUMBER} to {NUMBER}\)", text)
    return tuple(100 * float(found[i]) for i in (1, 3, 4)), found[2]


def forest():
    shown = [
        ("Changing the target of the search", None, None),
        ("Network instead of raw points", "network/report.md", "recovery, network - original"),
        ("Network with penalty on f″ instead of raw points", "second-order/search.txt", "recovery: bend - raw"),
        ("Spline instead of raw points", "second-order/search.txt", "recovery: spline - raw"),
        ("Adding exact derivatives", None, None),
        ("Exact f′ added", "true-derivatives/run.txt", "recovery: slope - values"),
        ("Exact f′ and f″ added", "true-derivatives/run.txt", "recovery: both - values"),
        ("Dividing the budget", None, None),
        ("Follow the scores instead of an equal split", "phase-4-final.txt", "recovery softmax - uniform_own"),
        ("Fixed rule added to the scores", "phase-4-final.txt", "recovery rule - softmax"),
        ("Right hypothesis given (upper limit)", "phase-4-balance.txt", "recovery oracle - uniform"),
    ]
    fig, ax = plt.subplots(figsize=(6.3, 3.35))
    ax.axvline(0, color="#8a8a8a", lw=1)
    for y, (label, path, start) in enumerate(shown):
        if path is None:
            ax.text(-0.02, y, label, transform=ax.get_yaxis_transform(), ha="right", va="center", weight="bold", color=INK)
            continue
        (mean, low, high), level = published(path, start)
        print("forest", label, mean, low, high, level)
        color = BLUE if low > 0 else "#7d7d7d"
        ax.plot([low, high], [y, y], color=color, lw=2, solid_capstyle="round")
        ax.plot(mean, y, "o", color=color, ms=7, mec="white", mew=1)
        ax.text(-0.02, y, label, transform=ax.get_yaxis_transform(), ha="right", va="center", color=INK)
        ax.text(1.01, y, f"{mean:+.1f}  ({low:+.1f} to {high:+.1f})".replace("-", "−"),
                transform=ax.get_yaxis_transform(), va="center", color=INK)
    ax.set(ylim=(len(shown) - 0.5, -0.6), xlim=(-16, 40), xlabel="difference in runs that found the law, percentage points")
    ax.set_yticks([])
    ax.spines["left"].set_visible(False)
    ax.grid(axis="x", color=GRID, lw=0.7)
    ax.set_axisbelow(True)
    save(fig, "forest")


def derivatives():
    log = rows("true-derivatives/run.jsonl")
    styles = {"values": ("Noisy values only", "#8a8a8a", "s"), "slope": ("+ exact f′", ORANGE, "^"), "both": ("+ exact f′ and f″", BLUE, "o")}
    laws = list(dict.fromkeys(r["law"] for r in log))
    count = {(a, l): sum(r["recovery"] in ("exact", "recovered") for r in log if (r["arm"], r["law"]) == (a, l))
             for a in styles for l in laws}
    laws.sort(key=lambda l: -sum(count[a, l] for a in styles))
    fig, ax = plt.subplots(figsize=(6.0, 3.5))
    for y in range(1, len(laws)):
        ax.axhline(y - 0.5, color="#f0f0f0", lw=0.7, zorder=0)
    for shift, (arm, (label, color, mark)) in zip((-0.27, 0, 0.27), styles.items()):
        ax.scatter([count[arm, l] for l in laws], [y + shift for y in range(len(laws))], color=color, marker=mark, s=26,
                   edgecolor="white", linewidth=0.8, label=label, zorder=2)
        print("derivatives", arm, sum(count[arm, l] for l in laws))
    ax.set_yticks(range(len(laws)), [l.replace("_", " ") for l in laws], color=INK)
    ax.set(ylim=(len(laws) - 0.5, -0.5), xlim=(-0.6, 30), xlabel="runs that found the law, of 40")
    ax.grid(axis="x", color=GRID, lw=0.7)
    ax.set_axisbelow(True)
    ax.legend(loc="lower right")
    save(fig, "derivatives")


def outcomes():
    log = lines("evaluation/phase-4-final.jsonl")
    log = [r for r in log if "arm" in r]
    names = {"uniform": "Equal split", "uniform_own": "Equal split, own operators", "softmax": "Follow the scores", "rule": "Scores plus a fixed rule"}
    kinds = ("law found", "not the law, but close everywhere", "close only inside the data", "not close")
    colors = ("#14539c", "#5b9fe8", "#b5d3f5", "#dedede")

    def kind(r):
        if r["recovery"] in ("exact", "recovered"):
            return 0
        return 1 if r["closeness"] == "close" else 2 if r["closeness_inside"] == "close" else 3

    total = np.bincount([kind(r) for r in log], minlength=4)
    print("outcomes", len(log), total, "close everywhere but not inside", sum(
        r["closeness"] == "close" != r["closeness_inside"] for r in log))
    fig, ax = plt.subplots(figsize=(6.3, 1.75))
    for y, arm in enumerate(names):
        share = np.bincount([kind(r) for r in log if r["arm"] == arm], minlength=4)
        share = 100 * share / share.sum()
        left = 0
        for k, (width, color) in enumerate(zip(share, colors)):
            ax.barh(y, width, left=left, color=color, height=0.66, edgecolor="white", linewidth=1.5,
                    label=kinds[k] if y == 0 else None)
            ax.text(left + width / 2, y, f"{width:.0f}", ha="center", va="center", color="white" if k == 0 else INK, fontsize=8)
            left += width
    ax.set_yticks(range(4), names.values(), color=INK)
    ax.set(ylim=(3.5, -0.5), xlim=(0, 100), xlabel="share of runs, %")
    ax.spines["left"].set_visible(False)
    ax.tick_params(length=0)
    ax.legend(loc="lower center", bbox_to_anchor=(0.36, 1.0), ncol=4, columnspacing=1.1, handlelength=1, fontsize=8)
    save(fig, "outcomes")


if __name__ == "__main__":
    race()
    forest()
    derivatives()
    outcomes()
