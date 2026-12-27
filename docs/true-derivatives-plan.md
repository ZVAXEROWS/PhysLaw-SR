# Do true derivatives help the search?

Experiment 1 of the [roadmap](research/experimental-roadmap.md). Status: **done. Stop:** no clear gain in recovery was shown. See the [result](#result).

## Question

If the search knew the **exact** f' and f'' of the law, would it find more laws than from the noisy values alone, at equal cost?

Nobody has exact derivatives of real data. This is an upper limit. If even perfect derivatives do not help, estimated ones have no chance and the idea ends here.

## What changes

| Arm | The fitness sees | Cost of testing a formula once |
|---|---|---:|
| Values | Noisy y | 1 evaluation |
| Slope | Noisy y and the true f' | 2 |
| Both | Noisy y, the true f' and the true f'' | 3 |

- Error = (value error + w · slope error + w · curvature error) / (1 + sum of the weights w). The value error is divided by the variance of y, the others by the mean square of the true derivative.
- Derivatives are used at the training and holdout points, for fitting constants and for fitness.
- **The final formula is still chosen by noisy validation values only**, in every arm. So a gain can only come from the search.
- Everything else is the search of the earlier tests: softmax budget, 100,000 evaluations.
- The three arms get the same data and the same random seeds.

## Laws

Ten new development laws, written down before any search ran on them, and not screened:

| Law | Formula |
|---|---|
| cooling | 2 + 6·exp(−0.7x) |
| decay_and_log | 3·exp(−0.5x) + 2·log(x) |
| power_over_line | 3·x^1.8 / (2 + x) |
| inverse_root_square | 6·x^(−0.5) + 0.3·x² |
| log_shifted | 3·log(1 + 2x) |
| log_damped | 5·log(x)·exp(−0.4x) |
| double_well | 0.1·(x² − 9)² |
| rational_peak | 5x / (1 + x²) |
| gompertz | 5·exp(−4·exp(−0.9x)) |
| planck | x² / (exp(0.6x) − 1) |

The roadmap also asked for oscillating laws. The search has no sine, so it could never write them down. They are left out.

## Weights

The weight w is chosen for each arm from 0.1, 1, 10 and 100, on the **old** development laws: ten laws, seeds 6410–6412, noise 1% and 3%, 480 searches. The weight that finds most laws wins. If equal, the lower mean log error over the whole range.

**Chosen:** 10 for Slope (11 of 60 laws), 100 for Both (14 of 60). For Both this is the edge of the list, so a larger weight might be better still. The list is not extended after seeing results. Table: `results/true-derivatives/tuning.txt`.

## The run

10 laws × 20 seeds (7400–7419) × noise 1% and 3% × 3 arms = **1,200 searches**. Run once.

## Pass rules

Main outcome: recovery, the share of runs that find the law. Two comparisons, each arm against Values, with 97.5% intervals over seeds.

- **Go on** to estimated derivatives if at least one arm has its whole interval above zero **and** a mean gain of at least 5 points.
- **Stop** in every other case. If both intervals end below +5 points, a useful gain is unlikely on these laws. If not, the answer is "not shown".
- The same intervals with laws resampled say whether the result may hold for other laws of this kind.
- Closeness, single noise levels and Both against Slope are reported for information only.
- No seeds are added and no weight is changed after the run.

## What this cannot show

- **Why.** The derivatives given here have no noise, so they carry information that the data does not have. A gain may come from cleaner information, not from derivatives as such. Experiment 2 must separate this.
- Whether **estimated** derivatives help.
- Anything about the ten test laws, which stay closed, or about other programs.

## Command

```bash
uv run python -m physlaw.ceiling run --seeds $(seq 7400 7419) --jobs 8 --log results/true-derivatives/run.jsonl
```

## Result

**Stop.** Even with perfect derivatives, a clear gain in the number of laws found was not shown. Run once, as planned; none undecided. The verdict was recalculated with separate code that uses nothing from the project, and agrees. Files: `results/true-derivatives/`.

Main outcome, laws found:

| Arm | 1% noise, of 200 | 3% noise, of 200 | All, of 400 | Against Values (97.5% interval) |
|---|---:|---:|---:|---|
| Values | 46 | 14 | 60 | |
| Slope | 42 | 29 | 71 | +2.7 points (−1.8 to +7.3) |
| Both | 45 | 37 | **82** | +5.5 points (−0.5 to +11.3) |

With laws resampled: −5.0 to +12.0 and −3.5 to +16.3.

- **This is "not shown", not "no effect".** For Both the interval only just reaches zero, and gains of up to 11 points are still possible. By the rule, the study stops here and no seeds are added.
- **Closer, but not found more often (for information).** Inside the data the typical error is about half that of Values with either arm. Over the whole range it is 0.56 times as large with Slope and 0.65 times with Both; only the first also holds with laws resampled.
- **By noise (for information).** At 1% there is no sign of a gain. At 3% Both finds 11.5 points more (95% interval 6.0 to 17.0), Slope 7.5 (3.0 to 12.0). This split was planned as information only, among several others, so it is a hint and not a finding. It fits the simple reading that clean extra information matters more when the values are worse.
- **By law:** the largest gain is on `cooling` (12, 23 and 26 of 40). Five laws stay at 4 of 40 or fewer in every arm, so they could show little.

### What it means

- The derivatives here were **perfect**, which no real data offers. Estimated ones are worse exactly where a gain might exist: in the smoothing test, the error of an estimated f'' was about 40 to 50% at 3% noise.
- Experiments 2 to 5 of the roadmap are therefore not run.
- A test at 3% noise and above would be a **new** hypothesis. It would need its own plan, new laws and new seeds, and an arm with noise-free values, to see whether derivatives do more than cleaner data.

### Limits

- Ten laws written by hand, one input, one search program.
- Every derivative costs a full evaluation, so Slope tries about half as many formulas as Values, and Both a third. With cheaper derivatives the result could differ.
- The weight for Both was the largest one tried.
- Without a second reviewer: checked by its author, with tests and separate code.
