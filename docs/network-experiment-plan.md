# Experiment: Network-Assisted Symbolic Regression

Status: **ran once on the development laws: inconclusive, see the [result](#result).** The spline control that is missing here was run later, with new seeds: [second derivatives](second-order-plan.md#results). The test laws are untouched. Separate from phases 1 to 5. The existing search and all recorded results stay unchanged.

**Question:** does a neural network between the data and the search give equations that behave closer to the true function than searching the raw data?

| Pipeline | Steps |
|---|---|
| `original` | Raw data → search → equation |
| `network` | Raw data → network → its predictions → the same search → equation |

## What the first network experiment showed

Experiment A (branch `experiment-a-network`) recovered 33 of 75 laws with a network, 51 of 75 without. Its likely cause was "small errors of the smoothed curve". Checked now on the ten development laws, 4 throwaway seeds each, without any equation search:

| Median squared error to the true law, divided by its variance | Clean data | 1% noise |
|---|---|---|
| Raw data | 0 | 1.4e-4 |
| Old network (Adam, 16 units) | 6.0e-6 | 4.0e-5 |
| Same size, L-BFGS, average of 5 starts | 2.4e-9 | 2.6e-5 |
| Highest accuracy score of the exact law, old → new network | 0.65 → 1.00 | 0.55 → 0.57 |

- **The old network was undertrained.** On clean data the exact law could not score well, so an imitation could win. Better training removes this.
- **With noise the gain is small.** No training recipe can remove an error that is in the data itself.
- Not explained by this: how much of the lost recovery came from it. Only the benchmark can show that.

## Modules

| File | Contents |
|---|---|
| `network.py` (new) | Network with configurable layers, starts and steps. NumPy and SciPy only |
| `function_error.py` (new) | The 1,000 points, error measures, exact match |
| `plots.py` (new) | Plots as SVG files, without a new package |
| `network_experiment.py` (new) | Runs both pipelines, saves everything, prints the report |
| `runlog.py` (new) | A log that can be continued after an interruption, shared with phase 5 |
| `phase4.make_portfolio`, `tasks.make_data`, `recovery.py`, `phase2` intervals | Reused, not changed |

## Protocol

- **Same for both:** data, splits, laws, noise (0 and 1%), seeds, evaluation budget, search settings (the tuned Softmax arm), 1,000 points.
- **Only the training target changes.** The network learns the train split and stops early on the validation split. Its predictions replace the train split. Holdout and validation stay real for both, so both are selected in the same way.
- **60 generated points,** as many as the real train split, inside its range. One evaluation then costs the same in both. The network does not predict beyond the data, where it is unreliable.
- **The true function** makes the data and judges the result. Neither pipeline gets it.

## Judging on 1,000 points

Evenly spaced centers over [0.5, 7.5], fixed. Data comes from [0.5, 5]; the rest is extrapolation. Every measure is given for the whole range and for both parts.

| Measure | Definition |
|---|---|
| MAE, RMSE, maximum error | Against the true function |
| Relative error | Only where the true value is above 1% of the output range; the number of points used is reported |
| Accuracy % | `100 · max(0, 1 − MAE / range)`, range = highest − lowest true value |
| Exact match | Same formula after SymPy simplification, and nowhere further from the true function than 1e-6 of its range |
| Recovered | The rule of this project: same formula, constants within 1% |

**Accuracy % is only a reading aid.** A flat line at the mean already gets about 75%, and one large extrapolation error can bring it to 0. It is never shown without MAE and RMSE. Exact match and recovery are separate columns: fitted constants on noisy data are almost never exact. For `network` an exact match is rare even on clean data, because the constants are fitted to its predictions. Recovery is the fair comparison.

An equation without a finite value at some point gets no error number, counts as the worst result, and is counted in the report.

**Costs, separately:** training time, prediction time, search time, total, evaluations.

**Verdict, fixed now:** `log10(RMSE network / RMSE original)` per law and seed, averaged over noise levels, 95% paired interval over seeds, and a second one with laws resampled too. Below 0 means the network helps. Errors are first divided by the output range and limited to 1e-6 to 1e3 of it, so that meaningless digits or one exploding equation cannot decide the result. Recovery difference is second. No verdict from single examples, and none with fewer than 5 seeds.

## Result

Ten development laws, 5 seeds, two noise levels, 100,000 evaluations: 100 runs per pipeline, none failed.

**Verdict: inconclusive.** log10(RMSE network / RMSE original) = +0.240, 95% interval −0.054 to +0.525. Above 0 means that the network is worse. With the laws resampled too: −0.180 to +0.610.

| | Clean, original | Clean, network | 1% noise, original | 1% noise, network |
|---|---|---|---|---|
| Recovered, constants within 1% | 29 of 50 | 25 of 50 | 9 of 50 | 7 of 50 |
| Exact | 29 | 3 | 0 | 0 |
| Median accuracy % | 100 | 100 | 99.6 | 99.6 |
| Median total seconds | 10.7 | 11.5 | 11.6 | 14.6 |

- **No sign that the network helps.** The error leans against it on clean data (+0.424, −0.129 to +0.947) and is level with 1% noise (+0.057, −0.180 to +0.301). Neither interval excludes 0, so this does not show that it hurts either.
- **Recovery** points the same way: −6 points (−14 to +2).
- **Exact matches are not a fair comparison.** The constants are fitted to the network's predictions, so they are slightly off even when the formula is right.
- **Accuracy hides the difference.** Both pipelines score almost the same, which is why the verdict uses RMSE.
- **Compared with experiment A**, where the old network clearly lost recovery (33 of 75 against 51), the gap is smaller. The laws, seeds and budget differ too, so this does not prove that the better training closed it.
- The smoothing control was needed only if the network won, so it is not run.

The verdict was recalculated from the saved predictions with separate code. Report with all laws and plots: [results/network/report.md](../results/network/report.md).

## Running it

```bash
uv run python -m physlaw.network_experiment run --seeds SEEDS --jobs 4 --out results/network
```

**Fixed before the first run:** seeds 7200 to 7204, development laws, budget 100,000, the default network, 8 processes. No seeds are added after the result.

Development laws run by default. `--final` uses the ten test laws: only after the phase 4 final test, once, and the report must say that they were used before. The folder then holds:

| File | Contents |
|---|---|
| `report.md` | For every law: the three functions, all measures, costs and plots. Then the verdict |
| `log.jsonl` | The plan, then every run with its equation in full precision (`equation`), errors and costs |
| `predictions/` | One CSV per law, seed and noise level: x, the three outputs and both errors at the 1,000 points. Always made again from the log, so they are not in git |
| `plots/` | Functions and errors per law and noise level, and MAE and RMSE of all laws |

- An interrupted run continues with the same command. `report --out FOLDER` writes the report again.
- Plots always show the first seed, so no example is chosen by its result.
- `--hidden`, `--starts` and `--steps` change the network. Choose them on development laws only.
- 100,000 evaluations take about 20 times longer than the rehearsal with 5,000, which took 17 seconds for 40 pairs with 8 processes.

## Review

One fresh review: no critical finding, 4 important, 6 minor, all fixed. The important ones: a dead process also lost the result of the other pipeline, saved equations were rounded, one seed could give a verdict, and an exploding equation could distort the error plot.

## Not included

- **Derivative matching:** a separate later experiment, [done with true derivatives](true-derivatives-plan.md#result).
- **A smoothing control.** Experiment A also ran a plain smoothing curve, which beat the network (42 of 75). If the network wins here, that control is needed before saying that the *network* helped, not smoothing in general.
- **The ten test laws.** They need `--final` and a separate decision.
