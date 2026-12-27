# Experimental roadmap

What was tested, what was not, and what should come next. Reasons are in the [research direction](research-direction.md).

## Where every idea stands

| Idea | Built | Tested | Result |
|---|---|---|---|
| **Original ideas** | | | |
| A. Search a formula for a trained network | Yes | Twice | First version worse than raw data, second inconclusive |
| B1. Gauss-Newton and Newton instead of Adam | Yes | Yes | Large gain on clean data, none at 1% noise. Newton no better than Gauss-Newton |
| B2. Penalty on f'' | Yes | Yes | No gain. A spline is closer to the truth |
| B2. The same, for the search | Yes | Yes | Inconclusive, no sign of a gain: raw 68, network with f'' penalty 55, spline 57 of 400 laws |
| B2. Symmetry from f'' | Yes | Yes | Better than raw values, no better than values without a constant and a line |
| B2. f' and f'' as fingerprint | Yes | Twice | No gain |
| **True** derivatives in the fitness | Yes | Yes | No clear gain in laws found: 82 and 71 against 60 of 400 |
| **Estimated** derivatives in the fitness | **No** | **No** | Stopped by the rule below |
| Second derivatives between two inputs | **No** | **No** | Needs several inputs |
| **Added later** | | | |
| Favor the right hypothesis, when it is given | Yes | Yes | Large gain: 61% against 31% |
| Follow the scores, fixed rule | Yes | Yes | Too small to matter, no difference |
| LLM splits the budget | Yes | **No** | A small model failed the entry test |
| LLM edits formulas, comparison with PySR and LLM-SR | Yes | **No** | – |

Details: [all results](../results.md), [second derivatives](../second-order-plan.md).

## The plan, in order

**Status: experiment 1 [ran](../true-derivatives-plan.md#result) and did not show a clear gain. By the stop rule, 2 to 5 are not run.** The table stays as it was planned.

Times assume this computer with 8 processes, 100,000 evaluations per search, and 20 seconds per search on one core. That is the measured 13 seconds plus half for the derivatives, which is a guess until it is timed. Nothing here costs money.

| # | Experiment | Runs | Computing | Difficulty | What it tells |
|---|---|---:|---:|---|---|
| 1 | **Ceiling:** values, + true f', + true f' and f''. 10 new development laws, 20 seeds, noise 1% and 3% | 1,200 | about 50 min | Medium: derivatives of trees, new fitness term, tests | Whether to go on at all |
| 2 | **Reason:** six arms with estimated derivatives, noise 1%, 3%, 10% | 3,600 | about 2.5 h | Small, after 1 | Prior, weighting or guidance |
| 3 | **Confirmation** on new test laws: the best arm, values, smooth values, ceiling; 50 seeds | 6,000 | about 4 h | Small | The claim, once |
| 4 | **PySR:** default, `denoise`, derivative loss | 1,800 | about 2 h at 30 s each | Medium: needs an installation (download, with permission) | Whether it holds outside this code |
| 5 | Number of points: 20, 60, 200, for the two best arms | 1,200 | about 50 min | Small | When data is scarce |

**Stop rule:** if experiment 1 shows no gain from true derivatives, 2 to 5 are not run and the result is written up as negative.

### Rules

- Laws, seeds, weights and pass rules are written down before each run. Weights are chosen on tuning seeds 6400 and up.
- New laws: the present ones have been used too often. The ten old test laws stay closed.
- Two outcomes per run, never merged: closeness and recovery ([how](../evaluation.md)).
- **Success** in 2 and 3: recovery better than both "values" and "smooth values", with 95% intervals above zero for new seeds **and** for new laws, corrected for the number of comparisons.
- **Failure:** the interval lies below +5 points. In between: inconclusive, and no seeds are added.

## Not worth doing now

- Newton for larger networks, stronger f'' penalties, parity from f'' with one input: tested, or answered by theory.
- Any combination of parts that have shown no gain.
- LLM budgets, until there is a free model that passes the [entry test](../phase-4-local-pilot.md). Two papers already do this with strong models.

## What a paper would need

| Goal | Needed |
|---|---|
| Now | Not publishable: no new method, and the comparisons use ten own laws and no outside baseline |
| Workshop | A new question. The plan was experiments 1 to 4 and a clear answer to "prior, weighting or guidance?", positive or negative. It stopped after 1 |
| Conference or journal | The same on a public benchmark such as SRBench, with several inputs, other search programs, real data, and an explanation in theory of when derivatives help |
