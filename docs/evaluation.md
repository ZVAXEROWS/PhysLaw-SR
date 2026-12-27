# How a discovered equation is judged

An equation gets **two separate answers**, and neither replaces the other:

1. **Closeness:** how far are its values from the true function?
2. **Recovery:** is it the true law?

The code is `src/physlaw/evaluation.py`.

## What was missing before

| Question | Before | Now |
|---|---|---|
| Error at each point, mean, largest | `function_error.py`, only in the network experiment and phase 5 | For any saved log with equations |
| Relative error | Same | Same |
| Normalized error, comparable between laws | Only on the 80 test points (NMSE) | NRMSE, largest error / range, R² |
| Inside and beyond the data | Inside to x = 5, beyond to 7.5 | Same, each with its own grade |
| Does it move like the law? | No | Error of the slope |
| Right structure, wrong constants | Counted as "missed", like any wrong formula | Its own level |
| Close but not the law | Counted as "missed" | Shown in a table of closeness against recovery |

The **search** was never the problem: its fitness uses only the numerical error on the data (`fitness.py`), and recovery is checked after the search ends. The **reports** were: phases 1 to 4 judged the methods by recovery alone.

One old number misleads: `accuracy` = 100 × (1 − mean error / output range). A flat line gets about 75%. Use NRMSE.

## Closeness

Measured without noise on 1,000 fixed points from x = 0.5 to 7.5. The data ends at 5.

- **NRMSE** = root mean squared error / standard deviation of the true values. 0 is perfect, 1 is a flat line at the mean.
- **close** ≤ 0.01, **rough** ≤ 0.2, **poor** above, **invalid** if the formula has no value somewhere.
- The limits are a choice, made before any new run was judged with them. The raw numbers are saved too.

## Recovery

| Level | Meaning |
|---|---|
| exact | The law, with an error below one millionth of the range |
| recovered | The law, every constant within 1%. **This is the old rule, unchanged** |
| structure | The same formula, but at least one constant is further off. Signs and whole exponents must match |
| different | Another formula |
| undecided, none | SymPy did not finish, or there is no formula |

## Example: the truth is 2x + 1

| Equation | NRMSE | Largest error | Slope error | Closeness | Recovery |
|---|---:|---:|---:|---|---|
| 2x + 1 | 0 | 0 | 0 | close | exact |
| 2.01x + 1.005 | 0.012 | 0.08 | 0.5% | rough, close inside the data | recovered |
| 2x + 1.5 | 0.124 | 0.5 | 0 | rough | structure |
| x² | 4.16 | 40.2 | 362% | poor | different |
| 8 (a flat line) | 1.03 | 8 | 100% | poor | different |

- Before, 2x + 1.5 and x² got the same label: "missed". Now they differ in every column.
- x² crosses the truth at x = 2.41. Only 1.4% of the points are close, so one crossing earns nothing.
- Row 2 shows why both answers are needed in the other direction too: a recovered law can miss the "close" limit, because small errors in the constants grow with x.

## The old runs, judged again

The saved equations of the final test were judged again. **This changes no verdict, and nothing was tuned with it.** No search ran on the test laws.

| | Of 6,160 runs |
|---|---:|
| The law was found | 1,873 (30%) |
| Close everywhere | 2,753 (45%) |
| Close everywhere, but **not** the law | 923 (15%) |
| Found the law, but not close everywhere | 43 (0.7%) |

Of the 4,287 runs that were filed as "missed":

- **2,777 (65%) are close to the law inside the range of the data.** Only 923 (22%) stay close beyond it.
- 54 have the right structure with wrong constants.
- 1,139 are poor or invalid over the whole domain.

So most misses are not bad fits. They are **other formulas that fit the data almost as well**, and most of them fail when x leaves the data. That is a limit of 60 noisy points on a short range, not only of the search.

The order of the methods is the same by both answers:

| Budget split | The law | Close everywhere |
|---|---:|---:|
| Equal split | 389 | 593 |
| Equal split, own operators | 471 | 687 |
| Follow the scores | 512 | 747 |
| Scores plus the rule | 501 | 726 |

12 runs that the original test counted as recovered do not pass here: the log keeps six digits of each constant, and the check uses other points. The original verdicts stand.

## Limits

- The truth must be known, so this works for test laws and not for real measurements.
- One input variable, one range. "Beyond" means 1.5 times the range of the data, not infinity.
- NRMSE averages. A short, sharp error shows better in the largest error, which is saved too.
- "Structure" means the form after SymPy simplifies it. A law that is a special case of a bigger formula counts as different.

## Use it

```bash
uv run python -m physlaw.evaluation results/phase-4-final.jsonl --by arm noise --out again.jsonl --jobs 6
```

It only reads the old log. The outputs for the final test, the balanced laws and the network experiment are in `results/evaluation/`.
