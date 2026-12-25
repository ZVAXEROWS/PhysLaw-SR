# Phase 2 test on harder laws

Status: **approved, run once, FAIL.** See [the result](#result-fail). The sections before the result are as approved. The failed gate in the [phase 2 plan](phase-2-plan.md#gate-result-fail) stays on record whatever happens here.

## Why harder laws

On clean data, random filling solves four of the five phase 1 laws before evolution starts. Those laws cannot show whether a change helps evolution, and phase 3 would have the same problem.

## How the laws were chosen

Fifteen candidates, screened with the **phase 1 search only**, on clean data. A law is kept when all three hold:

1. At 1% noise, the correct formula still pins its constants within 1% in at least 4 of 8 runs.
2. Random filling solves it in at most 25% of runs (8 runs stopped at 27,000 evaluations plus 8 full runs).
3. Evolution solves it in at least 2 of 8 runs within 300,000 evaluations.

Only laws with at most 2 of 8 in the first screening went on to the full runs.

| Kept law | Formula | Solved by filling (of 16) | Solved by evolution (of 8) |
|---|---|---|---|
| Power + log | `0.5x² + 3·log(x)` | 1 | 4 |
| Hill | `5x² / (4 + x²)` | 1 | 7 |
| Gaussian | `3·exp(−0.5·(x − 2.5)²)` | 4 | 6 |
| Two exponentials | `3·exp(−0.4x) − 3·exp(−2x)` | 0 | 3 |
| Logistic | `4 / (1 + 20·exp(−1.5x))` | 1 | 4 |
| Exponential + linear | `4·exp(−x) + 0.5x` | 4 | 5 |

| Dropped law | Reason |
|---|---|
| `1.5x·log(x)`, `5·log(x)/x`, `3/x² − 4/x` | Filling solves 8, 7 and 6 of 8 |
| `3x²·exp(−x)`, `2 + 3·exp(−1.2x)` | Filling solves 4 and 3 of 8 |
| `2x^1.5·exp(−0.8x)` | Filling solves 5 of 16 |
| `2x³/(exp(x) − 1)` | Evolution solves only 1 of 8 |
| Cubic, `2x^1.5 − 3x` | Constants not recoverable at 1% noise (1 and 2 of 8) |

## What this test can and cannot show

After the list was fixed, the fingerprint was checked on it: **"unclear" in 238 of 240 cases** (six laws, 20 seeds, clean and 1% noise). "Unclear" leaves the operators equal, so:

- **Operator weights: no test needed.** They change almost nothing on these laws. Their clean-data speedup was only on laws that random filling already solves.
- **Constraints: this is what the test measures.** In practice the question is: *do hard constraints help when evolution does the work?*

## The test

| Setting | Value |
|---|---|
| Arms | `phase1` and `both` |
| Laws | The six above, equal weight |
| Budget | 300,000 evaluations per run |
| Noise | 0 and 1% |
| Seeds | 1000 to 1013 (14, never used before) |
| Total | 336 searches |

Hard rules, from each law's known behavior on 0.5 to 7.5:

| Law | Rules |
|---|---|
| Hill, logistic | positive, increasing |
| Power + log | increasing |
| Gaussian, two exponentials, exponential + linear | positive |

**Pass rule, unchanged from the first gate.** It passes if at least one holds, using 97.5% intervals paired by law and seed:

1. Clean data: the whole interval of the evaluation ratio (`both / phase1`) is below 1. A missed run counts as the full budget.
2. 1% noise: the whole interval of the recovery difference is above 0.

**Why 14 seeds:** from the spread seen in screening, 14 give about an 80% chance to confirm a true ratio of 0.7 on clean data. A smaller gain, such as 0.8, would need about 35 and will probably be missed.

No seeds are added afterwards, and there is no third test of these same parts.

## Decided in advance

| Result | Operator weights | Constraints |
|---|---|---|
| Pass | Off by default | On when the task declares them |
| Fail | Off by default | Off by default |

Either way the code stays, both parts remain available as options, and phase 3 starts next. Phase 3 uses these six laws as development tasks. They must not be reused as unseen test laws in phase 4.

## Result: FAIL

336 searches, code at commit `de68025`, exactly as approved. Full output: [results/phase-2-hard-laws.txt](../results/phase-2-hard-laws.txt).

| `both` against `phase1` | Result | 97.5% interval | Needed |
|---|---|---|---|
| Evaluations, clean data | 1.10 | 0.91 to 1.34 | all below 1 |
| Recovery, 1% noise | +0.04 | −0.08 to +0.15 | all above 0 |

Recovered runs of 14 (`phase1` / `both`):

| Law | Clean | 1% noise |
|---|---|---|
| Power + log | 10 / 12 | 3 / 2 |
| Hill | 12 / 12 | 4 / 5 |
| Gaussian | 11 / 14 | 7 / 7 |
| Two exponentials | 6 / 0 | 1 / 0 |
| Logistic | 7 / 6 | 1 / 3 |
| Exponential + linear | 14 / 13 | 11 / 13 |

- **No measurable gain.** On clean data the interval excludes a speedup larger than about 9%. At 1% noise the interval is wide, so a small gain or loss in recovery is still possible.
- **Two exponentials, 6 against 0:** the rule does not reject the answer. All six formulas that `phase1` recovered obey it. The rule rejects about 30% of the formulas the search scores on this law, which changes its path. This is one law of six, noticed after the run, so it could be chance.
- **Fingerprint:** "unclear" in 165 of 168 datasets, so `both` tested the constraints almost alone, as expected.

**Decision, as fixed in advance:** operator weights and constraints are both off by default and stay available as options. There is no third test. Phase 3 is next and uses these six laws.

## Code needed

- `HARD_LAWS` in `tasks.py`, with the rules above.
- `--laws` and `--arms` options in `phase2.py`.
- Tests that every hard law obeys its own rules and is recognized by the recovery check.
- Results written off the external drive first, because it disconnected during the last long run.
