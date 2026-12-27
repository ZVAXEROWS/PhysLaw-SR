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
