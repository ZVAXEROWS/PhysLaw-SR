# Second derivatives: the plan

Written and committed before any run on the seeds below. Results go into a section at the end; the rules are not changed after that.

## Why this was stopped, and why it is open again

The project began with two ideas: a neural network helps to find a simple equation (A), and second derivatives help too (B1, B2). Only A was built. `docs/side-experiments.md` had a rule: start B only if A beats raw data at some noise level. A did worse (33 against 51 of 75 laws found), so B was closed.

- **B1 and B2 were never tested.** No code for them existed. They were closed by that rule and nothing else.
- **The rule does not follow from the mathematics.** B1 is a question about training, B2 smoothness about estimating a curve, B2 symmetry about describing a function. None of them needs A to win.
- **A was weaker evidence than it looked.** Its network was not fully trained: its squared error on clean data was about 2,500 times that of the later network. How to train it is exactly question B1.
- **Two technical notes were real, but only limits.** Symmetry needs data on both sides of zero, and all laws here use x > 0: new functions solve that. Second derivatives taken from noisy points are poor: that is a reason to test, not an answer.

## Two different second derivatives

| | of what | by what | used for |
|---|---|---|---|
| B1 | the training error | the weights | better training steps |
| B2 | the learned function | the input x | smoothness, symmetry, fingerprint |

## The four experiments

All use the same small network (one layer, 16 tanh units, 49 weights) with derivatives written out by hand and checked against finite differences.

### 1. Race (B1): Adam, Gauss-Newton, Newton

- **Hypothesis H1:** with equal processor time and equal starting weights, Gauss-Newton gives a curve closer to the true function than Adam. **H2:** full Newton does better than Gauss-Newton.
- Gauss-Newton and Newton share the same damping; only the matrix differs. Every method keeps the weights with the lowest error on the 20 validation points.
- Adam's learning rate is the best of four on tuning seeds 6400–6403: **0.01** (`results/second-order-adam-tuning.txt`). The other two methods were not tuned.
- 10 development laws, seeds 7300–7319, noise 0 and 1%, 0.05, 0.2 and 1 second. The verdict is at 1 second.
- Measure: log10 of the normalized error of f against the true law. Two noise levels × two comparisons, so 98.75% intervals.

### 2. Smooth (B2): a penalty on f''

- **Hypothesis H3:** a penalty on the network's f'' gives a curve closer to the truth than (a) no penalty, (b) weight decay, (c) a smoothing spline.
- (b) checks that it is about f'' and not about any penalty. (c) checks that the network is needed: a smoothing spline is the classic way to penalize f''.
- The strength is the best of 8 on the validation points, 0 included. All arms see the same 80 points. All networks are trained with Gauss-Newton and stop early, so "no penalty" is already a careful baseline.
- 10 development laws, seeds 7320–7339, noise 1%, 3% and 10%, averaged. Three comparisons, 98.33% intervals.

### 3. Search (B2): does smoothing help to find the law?

- **Hypothesis H4:** the search on data smoothed with the f'' penalty beats the search on raw data, and on spline-smoothed data. **Two separate verdicts:** closeness (log10 NRMSE over the whole domain) and recovery of the law.
- Only the values the formulas are fitted to change. Holdout, validation and test points stay raw. Same search as the final test (softmax arm, its fixed settings, 100,000 evaluations).
- It runs whatever experiment 2 says. Stopping one idea because another failed is the mistake this plan corrects.
- 10 development laws, seeds 7340–7359, noise 1% and 3%, four arms, 1,600 searches. Two comparisons per outcome, 97.5% intervals.

### 4. Symmetry (B2): even, odd or neither

- **Hypothesis H5:** f'' tells the symmetry better than the values do.
- f'' forgets a + b·x, so x² + 3x still looks even. But the same can be done without f'': take the constant and the line out of the values. So there are two rivals: the **raw values**, and the **values without a + b·x**. Only a win over the second shows that f'' itself is useful.
- 18 new functions on both sides of zero, 6 per class, 4 of them hidden by a line or a constant. They are not used in any search.
- Thresholds come from 300 random functions, never from the 18. Seeds 7360–7369, noise 0, 3% and 10%. Two comparisons, 97.5% intervals. The same detectors on a spline are for information.

## Rules for every verdict

- Differences are paired by law and seed. The interval resamples seeds within laws; a second one resamples laws too.
- **Supported:** both intervals are on the better side. **Only on these laws:** the first is, the second is not. **Rejected here:** both are on the worse side. **Inconclusive:** the rest.
- One run each. A failed result stays. The ten test laws are not used.

## Cost, measured on throwaway seeds

| Experiment | Jobs | Processor time | With 6–8 processes |
|---|---:|---:|---:|
| Race | 400 | 20 min | 4 min |
| Smooth | 600 | 23 min | 5 min |
| Search | 1,600 | 3.7 h | 35–45 min |
| Symmetry | 540, plus 300 for the thresholds | 18 min | 4 min |

Under 1 GB of memory, no graphics card, no download, nothing paid.

## Not part of this, and why

| Idea | Judgement | Cost to try |
|---|---|---|
| Matching the slope f' of a formula to a smoothed slope, as an extra term in the fitness | Promising: it uses the network where it may be better, not as a replacement for the data. Changes the fitness, so it needs its own plan. | Claude builds and tests it in under an hour; 1–2 h of computing |
| The f'' fingerprint from a network instead of a spline | Worth it only if experiment 2 shows better f'' than the spline. | Claude: under half an hour; 1 h of computing |
| Curvature between two inputs (∂²f/∂x∂y = 0 means f splits into a sum) | The most promising use of second derivatives, as in AI Feynman. Needs laws with several inputs, which this project does not have. The largest: new laws, a search with several inputs, new tests. Claude: a few hours; computing unknown until timed |
| Full Newton on larger networks | Not worth it: the matrix grows with the square of the weights, and 49 weights are enough here. | – |
| Second derivatives of raw noisy points | Not worth it: noise grows as 1/h² when points get closer. | – |

## Results

Run once, as planned. All verdicts were recalculated from the logs with separate code that uses nothing from the project, and agree. Logs and full tables: `results/second-order/`.

| Hypothesis | Verdict |
|---|---|
| H1. Gauss-Newton gets closer to the truth than Adam | **Supported on clean data. Inconclusive at 1% noise** |
| H2. Newton beats Gauss-Newton | **Rejected on clean data. Inconclusive at 1% noise** |
| H3. A penalty on f'' gives a better curve | **Not supported:** inconclusive against no penalty, worse than weight decay on these laws, **rejected** against a spline |
| H4. The search does better on data smoothed with that penalty | **Inconclusive** for closeness and for recovery, against raw data and against a spline |
| H5. f'' shows symmetry better than the values | **Only on these functions** against raw values. **Inconclusive** against values without a + b·x |

### 1. Race

Median error of the learned function (NRMSE) after 1 second of processor time:

| | Clean | 1% noise |
|---|---:|---:|
| Adam | 0.0015 | 0.0055 |
| Gauss-Newton | 0.000001 | 0.0061 |
| Newton | 0.000001 | 0.0063 |

- **Clean:** Gauss-Newton − Adam = −3.11 powers of ten (98.75% interval −3.16 to −3.05), so about 1,300 times closer. Errors below 10⁻⁶ count as 10⁻⁶, so the real gap is at least this large.
- Newton − Gauss-Newton = +0.16 (0.12 to 0.20): an error 1.4 times as large. Why was not studied.
- **1% noise:** +0.03 (−0.004 to +0.061) and −0.003 (−0.021 to +0.013). The training error is lower with Gauss-Newton, the true error is not: the noise is the limit, not the training.
- Speed still counts. At 1% noise Gauss-Newton is as good after 0.05 s as Adam after 1 s.

So experiment A failed partly because of its training, but better training only removes the network's own error. It does not remove noise.

### 2. Smooth

Median error of f, f' and f'':

| Noise | Curve | f | f' | f'' |
|---|---|---:|---:|---:|
| 1% | Network, no penalty | 0.0053 | 0.024 | 0.17 |
| | Network, penalty on f'' | 0.0055 | 0.026 | 0.20 |
| | Spline | 0.0055 | 0.039 | 0.44 |
| 3% | Network, no penalty | 0.016 | 0.064 | 0.40 |
| | Network, penalty on f'' | 0.016 | 0.067 | 0.41 |
| | Spline | 0.013 | 0.070 | 0.53 |
| 10% | Network, no penalty | 0.047 | 0.19 | 0.85 |
| | Network, penalty on f'' | 0.046 | 0.17 | 0.74 |
| | Spline | 0.037 | 0.13 | 0.64 |

- **Against no penalty:** +0.002 powers of ten (98.33% interval −0.006 to +0.009). Nothing. Stopping early already smooths the network. For information: a little worse at 1% noise, a little better at 10%.
- **Against weight decay:** +0.011 (0.001 to 0.021). If anything, the ordinary penalty is better.
- **Against the spline:** +0.045 (0.030 to 0.060), about 11% more error, also with laws resampled.
- **Not planned, for information:** at 1% noise the network's f'' is closer to the truth than the spline's in 92% of the pairs, at 10% in 40%. So a network may be the better source of derivatives when noise is low. This needs its own test.
- All curves used the same 80 points, but in different ways: the spline fits all of them, a network fits 60 and stops on 20.

### 3. Search

1,600 searches, 400 per arm, none undecided:

| The search is fitted to | The law | Close everywhere | Close inside the data |
|---|---:|---:|---:|
| Raw points | **68** | **121** | 231 |
| Network, no penalty | 59 | 114 | 241 |
| Network, penalty on f'' | 55 | 104 | 228 |
| Spline | 57 | 112 | **248** |

| Penalty on f'' against | Closeness, powers of ten (lower is better) | Recovery, points |
|---|---|---|
| Raw points | +0.07 (97.5% interval −0.05 to +0.19) | −3.3 (−7.8 to +1.5) |
| Spline | +0.03 (−0.08 to +0.13) | −0.5 (−4.8 to +4.0) |

- **No verdict is clear, and no number points to a gain.** On these laws, a gain in recovery of more than 1.5 points over raw data is outside the interval.
- Reason that fits the numbers, not tested: fitting the constants of a formula to many points already averages the noise. Smoothing first cannot add information, and it leaves errors that are connected from point to point.
- Most formulas are close inside the data in every arm. The law is found in 14 to 17% of the runs.

### 4. Symmetry

Share of right answers, 540 cases per detector:

| Detector | Network | Spline |
|---|---:|---:|
| Raw values | 78% | 78% |
| Values without a constant and a line | 94% | 94% |
| f'' | 94% | 98% |

- **Against raw values:** +16.5 points (97.5% interval 14.4 to 18.3). With functions resampled −1 to +37, so it holds only for this list. The whole gain comes from the four functions with a hidden line or constant, where raw values are always wrong. How large it is depends on how many of those are in the list.
- **Against values without a + b·x:** +0.4 points (−1.9 to +2.4). f'' is not needed.
- With 10% noise, f'' from the network drops to 85%, the values stay at 94%.
- For information: f'' from the **spline** was 4 points better than the values (2.6 to 5.6), not with functions resampled.
- The network and the spline got the same thresholds. That was checked: their numbers differ in all 300 calibration cases, the grid of thresholds is just coarse.

### What this means

- **Second derivatives by the weights** are worth using to train small networks, mostly for speed and clean data.
- **Second derivatives by the input** gave no gain in any of the uses tested with one input variable.
- **Open at that time:** derivatives inside the fitness, [tested since](true-derivatives-plan.md#result), and between several inputs. See the [roadmap](research/experimental-roadmap.md).

### Limits

- Ten development laws that were used many times before, and 18 functions chosen by hand.
- One network size. One damping rule for Gauss-Newton and Newton, not tuned; Adam's rate was tuned, with a fixed rate and no schedule.
- There was no second reviewer: the code and results were checked by their author, with tests and separate code.
