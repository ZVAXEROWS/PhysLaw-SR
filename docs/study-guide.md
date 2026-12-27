# PhysLaw-SR study guide

What to know to follow this project: the idea, the code, and how we work. Read it in order. Each part ends with something to try.

**Contents:** [1. The idea](#1-the-idea) · [2. Concepts](#2-concepts-to-study) · [3. The code](#3-the-code) · [4. What comes next](#4-what-comes-next-the-budget-allocator) · [5. Reading an experiment](#5-reading-an-experiment) · [6. How we work](#6-how-we-work) · [7. Study plan](#7-study-plan) · [8. Glossary](#8-glossary)

## 1. The idea

We have numbers `(x, y)` and want the formula that made them. Normal regression fits the constants of a formula you already chose. **Symbolic regression** searches for the formula itself.

The project asks: **can what a neural network learns from the data, above all its first and second derivatives, help to find that formula?** "No" is a valid answer.

It has three strands on one shared search:

1. **Learned functions.** Put a network or another smoother between the data and the search. Does the search find better formulas?
2. **Mathematical properties.** Slope, curvature and symmetry say something about the law. Can the search use it?
3. **Budget.** The search space is huge, so compute is the limit. Several searches run in parallel, one per hypothesis: "it is exponential", "it is a power law", and so on. Who should get more compute? A formula can decide, or an LLM that reads the evidence. The LLM never writes the answer.

The fitness function alone decides which formula is good.

Strands 1 and 2 are where the project started. Strand 3 came later and got most of the work, so most phases below are about it. What is known in the literature: [review](research/literature-review.md) and [novelty](research/novelty-assessment.md).

### Where the budget strand is

| Phase | Builds | Status |
|---|---|---|
| 1 | One search population | Done |
| 2 | Fingerprint, operator weights, constraints | Built, but it failed both of its tests, so its parts are off by default. See the [first](phase-2-plan.md#gate-result-fail) and [second](phase-2-hard-laws-test.md#result-fail) result |
| 3 | Parallel populations, budget by formula | Built, but its gate failed. See the [phase 3 result](phase-3-plan.md#gate-result-fail). A [second test](phase-3-own-operators-test.md#result-pass), with own operators per family, passed |
| 4 | LLM allocator and the main ablation | [Stages A and B](phase-4-plan.md) done: balance gate passed, all arms without LLM built and tuned. The arms with an LLM are built too and can use a free local model, but they are not tuned and have not run. Paid calls are cancelled, and the [pilot](phase-4-local-pilot.md#result-fail) with a small local model failed: 20.1% right, chance is 20%. The [final test without an LLM](phase-4-final-test.md) is done |
| 5 | LLM tree edits, comparison with PySR and LLM-SR | [Built](phase-5-plan.md), nothing measured. The editor is off by default |

So **no LLM has allocated any budget yet**. A small local model only answered the questions of the pilot, which never changed a budget. The other two strands are in section 5.

## 2. Concepts to study

### Expression trees

A formula is stored as a tree. `2.5 * exp(-0.6 * x)` is:

```
      mul
     /   \
   2.5   exp
          |
         mul
        /   \
     -0.6    x
```

It has 6 nodes, so its **size** is 6. Replace the constants with `C` and you get its **skeleton**: `(C * exp((C * x)))`. The skeleton is the structure; the constants are details.

This gives two different problems:

- **Find the skeleton:** discrete, and hard. Done by genetic programming.
- **Find the constants:** continuous, and easier. Done by least squares.

### Genetic programming

Evolution applied to trees:

- **Population:** many candidate formulas at once.
- **Selection (tournament):** pick 5 at random, and the best one becomes a parent.
- **Crossover:** put a random piece of one parent into another.
- **Mutation:** change an operator, a constant or a subtree.
- **Steady-state:** make one child at a time. It replaces a weak individual if it is better. There are no generations, so we can stop at any exact budget.

### Fitting constants

For a fixed skeleton, find constants that minimize `sum((prediction - y)²)`. This is **nonlinear least squares**. It starts from a guess and improves step by step, so a bad start or too few steps can make a *correct* skeleton look bad. That happened in phase 1 (section 6).

### Fitness

- **NMSE:** mean squared error divided by the variance of `y`. 1 means "no better than predicting the mean"; 0 is perfect.
- **Accuracy:** NMSE on a log scale, from 0 to 1. NMSE `1e-2` scores 0.25, `1e-4` scores 0.5, `1e-8` or lower scores 1. Without the log, a close imitation would score almost the same as the true law.
- **Complexity penalty:** `λ · size / max_size`. Bigger formulas pay more.
- **λ decays during the search,** from 0.6 to 0.03. Early on we want small, simple structures; later we allow detail.
- **Bloat:** formulas growing larger without getting really better. The penalty fights it.

### Data splits

| Split | Used for |
|---|---|
| Train | Fitting constants, accuracy |
| Holdout (the largest `x` values) | Does it hold beyond the training range? |
| Validation | Choosing the final formula |
| Test | Reporting only. Using it earlier would be **leakage** |

### Budget

**One evaluation = one prediction of one formula on one split.** Constant fitting counts too, and uses most of the budget. Methods can only be compared fairly at an equal budget.

### Recovery

A low error does not prove we found the law, because a wrong formula can imitate it closely. **Recovered** means: after simplification it is the same formula, with constants within 1%. These are all the same exponential law:

- `2.5 * exp(-0.6x)`
- `2.5 * 0.5488^x`
- `1.822^(1.527 - x)`

**Recovery rate** says in how many runs we found the real law. It is not the only answer: `2x + 1.5` is not the law `2x + 1`, but it is far better than `x²`. So we also report **closeness**, and never mix the two. See [evaluation](evaluation.md).

> **Try:** by hand, show that `1.822^(1.527 - x)` equals `2.5 * exp(-0.6x)`. Hint: `ln(1.822) ≈ 0.6`.

## 3. The code

### One search, start to finish

```
tasks.py          make noisy data from a known law
   ↓
population.py     create or breed a candidate tree   ←──────────┐
   ↓                                                            │
fitting.py        fit its constants on train                    │ repeat until
   ↓                                                            │ the budget
fitness.py        score it, and count every evaluation          │ is spent
   ↓                                                            │
population.py     keep it if better, remember the best   ───────┘
   ↓
recovery.py       is the best formula the true law?
   ↓
gate.py           repeat for all laws and seeds, then PASS or FAIL
```

### File by file, in reading order

| File | Read it for |
|---|---|
| [expr.py](../src/physlaw/expr.py) | `Node`, `evaluate`, `skeleton`. Everything uses these |
| [tasks.py](../src/physlaw/tasks.py) | The five laws, and `make_data` for the splits |
| [fitness.py](../src/physlaw/fitness.py) | `Counter`, `accuracy`, `lambda_at`, `penalized` |
| [fitting.py](../src/physlaw/fitting.py) | `fit_constants`, and how each evaluation is charged |
| [population.py](../src/physlaw/population.py) | The heart. Start at `run`, then `_step`, `_breed`, `_score` |
| [recovery.py](../src/physlaw/recovery.py) | The hardest file. Read `is_recovered` and `_matches` first |
| [gate.py](../src/physlaw/gate.py) | How runs are repeated and judged |
| [fingerprint.py](../src/physlaw/fingerprint.py) | Phase 2: measures the shape of the data before the search |
| [search_space.py](../src/physlaw/search_space.py) | Phase 2: makes unlikely operators rarer, with a reason for each |
| [constraints.py](../src/physlaw/constraints.py) | Phase 2: rules such as "always positive" that reject a formula |
| [phase2.py](../src/physlaw/phase2.py) | Phase 2: compares the search with and without these parts |
| [families.py](../src/physlaw/families.py) | Phase 3: starting trees for each hypothesis |
| [allocator.py](../src/physlaw/allocator.py) | Phase 3: turns scores into budget shares |
| [portfolio.py](../src/physlaw/portfolio.py) | Phase 3: runs the five populations in rounds |
| [phase3.py](../src/physlaw/phase3.py) | Phase 3: compares Uniform, Softmax and Oracle |
| [advice.py](../src/physlaw/advice.py) | Phase 4: what an advisor may see, and the fixed rule |
| [llm.py](../src/physlaw/llm.py), [local.py](../src/physlaw/local.py) | Phase 4: asks a model, keeps every answer in a file |
| [phase4.py](../src/physlaw/phase4.py) | Phase 4: tunes and compares the arms |
| [editor.py](../src/physlaw/editor.py) | Phase 5: the list of allowed edits. Start at `apply` and `menu` |
| [baselines.py](../src/physlaw/baselines.py) | Phase 5: PySR and a small LLM-SR on the same data |
| [network_experiment.py](../src/physlaw/network_experiment.py) | Side experiment: network, then search. Read [function_error.py](../src/physlaw/function_error.py) for the error measures |
| [evaluation.py](../src/physlaw/evaluation.py) | Closeness and recovery as two answers. Start at `assess` |
| [curvature.py](../src/physlaw/curvature.py) | A small network with exact derivatives; Adam, Gauss-Newton and Newton |
| [symmetry.py](../src/physlaw/symmetry.py), [second_order.py](../src/physlaw/second_order.py) | The experiments on second derivatives |
| [ceiling.py](../src/physlaw/ceiling.py) | True derivatives in the fitness. The derivatives of a formula are in `expr.jet` |
| [phase5.py](../src/physlaw/phase5.py) | Phase 5: tests the editor, compares the methods |

Each one has tests in `tests/` (`expr.py` → `tests/test_expr.py`). **When a function is unclear, read its tests first:** they show the input and the expected result.

### Try it

Save this as `try.py` in the project folder:

```python
import numpy as np
from physlaw.expr import X, const, node, skeleton, to_text
from physlaw.fitness import Counter
from physlaw.fitting import fit_constants
from physlaw.population import Population
from physlaw.recovery import is_recovered
from physlaw.tasks import DEV_LAWS, make_data

law = DEV_LAWS["exponential"]  # 2.5 * exp(-0.6 x)
data = make_data(law, np.random.default_rng(0))

# 1. Right structure, wrong constants: fitting fixes it
guess = node("mul", const(1.0), node("exp", node("mul", const(-0.1), X)))
counter = Counter(1000)
fitted, error = fit_constants(guess, data.train, counter)
print(skeleton(guess), "->", to_text(fitted), "using", counter.spent, "evaluations")

# 2. No structure given: search for it
search = Population(data, Counter(40_000), np.random.default_rng(1))
search.run()
for spent, best in search.history:
    print(spent, round(best.val_fitness, 3), to_text(best.expr))
print("recovered:", is_recovered(search.best.expr, law, data.test))
```

```bash
uv run python try.py
```

Part 1 solves it in 18 evaluations. Part 2 prints each new best formula. Shortened:

```
36    0.067  ((-2.16288 / (exp(-13.5244) - exp(x))) / ((x + x) / (x / exp(-1.23833))))
612   0.12   (((0.813344 - 0.364765) - -0.758164) / x)
1193  0.279  (19.2262 - exp(((x * 2.88426) * (x ** -0.984648))))
2950  0.987  ((exp((0.916291 / x)) / 1.82212) ** x)
9940  0.988  (-1.98014 / (-0.792055 * (1.82212 ** x)))
recovered: True
```

Three things to notice:

- **The score jumps** from 0.29 to 0.99. Once the structure is right, the constants follow.
- **Line 2950 is already the exact law** in a strange form. This is why recovery needs simplification and not text comparison.
- **The last step only makes it smaller.** Same function, 8 nodes down to 7, so a slightly better score.

> **Try:** change the law to `"logistic"`. It will probably fail at this budget. Which wrong formula does it settle on, and how good does it look?

## 4. What comes next: the budget allocator

This is the core of the budget strand. Each round, population `i` gets this share of the budget:

```
w_i = ε/k + (1 − ε) · softmax(s_i/τ + β·a_i)
```

| Symbol | Meaning |
|---|---|
| `s_i` | How well population `i` is doing, compared with the others |
| `a_i` | The LLM's advice, from −1 to 1 |
| `β` | How much the advice counts. `β = 0` means formula only |
| `τ` | Temperature. Low = the leader takes almost everything; high = nearly equal shares |
| `ε` | Safety floor, so no hypothesis dies too early |
| `k` | Number of populations |

**Example:** five populations, one clear leader, `τ = 1`, `ε = 0.1`. The formula alone gives the leader 70% of the budget. With `β = 1` and full advice against the leader, it drops to 28%.

**Why the LLM might help:** early scores can mislead. A polynomial can fit part of an exponential curve well. The formula sees only the score, while the LLM also sees the *shape* of the errors.

**Why the LLM does not see the scores:** it could simply repeat them, and that would look like reasoning.

To claim success, the combined allocator must beat all three of these:

- **Softmax only:** is the LLM needed at all?
- **Shuffled advice:** does it matter *which* hypothesis gets the advice?
- **Rule advice:** could a simple fixed rule give the same advice?

Full details are in the [design](physlaw-sr-design.md).

## 5. Reading an experiment

**An ablation** removes or replaces one part and keeps everything else equal. The difference then comes from that part.

Ask these questions about every result table:

1. **What is the control?** Without one, "it got better" means nothing.
2. **Was the budget equal?**
3. **How many seeds?** A seed fixes the randomness of a run. 2 of 3 is weak evidence; 40 of 60 is much stronger.
4. **What is the ceiling?** The best result possible. If even the correct formula fails under heavy noise, the search is not to blame.
5. **Were settings tuned on the same runs that are reported?** Then the result looks better than it is.

### Example: experiment A

Your idea: train a neural network on the data, then search for a formula that describes the network.

| Arm | The search sees | Role |
|---|---|---|
| Raw | Noisy data | Baseline |
| Network | The network's smooth output | The idea |
| Spline | A plain smoothing curve | Control: is it the network, or just smoothing? |

If Network and Spline both beat Raw equally, smoothing helped and the network is not needed.

**What happened:** Raw 51/75, Network 33/75, Spline 42/75. The network made the search worse. The code and full results are on the branch `experiment-a-network`, which is not merged. The original idea is in [side-experiments.md](side-experiments.md).

**Later finding:** that network was trained too weakly, so even the exact law could not score well on its output. A [new version](network-experiment-plan.md) with better training came closer, but gave no clear answer: 32 against 38 of 100 laws.

### Example: a rule that closed the wrong door

The first plan said: work on second derivatives only if experiment A succeeds. A failed, so three other ideas were closed without a test. But they did not depend on A. One of them, how to train the network, was even a possible reason why A failed.

**The lesson:** before a failed test closes another idea, ask whether that idea really needs the first one.

They have now been tested: [second derivatives](second-order-plan.md#results). There are two kinds, and they are easy to confuse:

- **By the weights:** how the training error bends when a weight changes. It gives better training steps. Gauss-Newton uses a cheap version of it, Newton the full one, Adam none.
- **By the input:** how the learned curve bends, f''(x). It says something about the law.

## 6. How we work

```
idea → design → plan → failing test → code → gate → fresh review → merge
```

- **Design before code.** You approve it first.
- **Test first.** Write the test and watch it fail, then write the code. A test that never failed proves nothing.
- **Gate.** Each phase has a pass rule fixed in advance. If it fails, we find the cause and never loosen the rule.
- **Fresh review.** A reviewer who did not write the code checks it.
- **Branches.** `main` holds finished work, and each new piece gets its own branch.

### A real example from phase 1

1. The gate failed: logistic 0 of 3.
2. We did not guess. We tested fitting alone, giving it the *correct* logistic structure. It succeeded from only 1–3% of starting points, because fitting stopped after 40 evaluations.
3. While testing the fix, a 7-node formula with a near-perfect score was marked "missed". So the **recovery check** was wrong too: it rejected true laws and could accept false ones.
4. We fixed both, with tests, and the gate passed with logistic 2 of 3.

The lesson: when a result looks bad, check the measuring tool as well as the method.

### Commands

Run all tests:

```bash
uv run pytest
```

Run the phase 1 gate (a few minutes):

```bash
uv run python -m physlaw.gate --seeds 0 1 2 --jobs 8
```

## 7. Study plan

Move on when you can answer the question without looking.

| Step | Study | You are ready when you can answer |
|---|---|---|
| 1 | Section 1 and expression trees | Why are the skeleton and the constants two separate problems? |
| 2 | `expr.py`, `tasks.py` and their tests | How would you build `4 / (1 + 20·exp(-1.5x))` with `node`? |
| 3 | Least squares, NMSE, `fitting.py`, `fitness.py` | Why can a correct skeleton get a bad score? |
| 4 | Genetic programming, `population.py` | What happens to a child that is worse than what it would replace? |
| 5 | Recovery, `recovery.py` | Why is a low test error not enough? |
| 6 | Run `try.py`, then the gate | Which law is hardest, and why? |
| 7 | Softmax and section 4 | What do `β = 0` and a very small `τ` each do? |
| 8 | Ablations and section 5 | Why do we need the Shuffled arm? |
| 9 | [Design](physlaw-sr-design.md), sections 2 to 4 | What result would prove the LLM useless here? |

### Background topics

Search for these if a section feels unclear:

- **Math:** logarithms and exponent rules, first and second derivatives, even and odd functions, variance, softmax.
- **Fitting:** nonlinear least squares, the Gauss-Newton method, local minima.
- **Search:** tournament selection, bloat, exploration against exploitation.
- **Statistics:** overfitting, data leakage, confidence intervals, paired comparison.
- **For phase 2:** numerical derivatives of noisy data, log-log plots, the Fourier transform (FFT).
- **For phase 4:** multi-armed bandits, the classic form of the budget problem.

You have already read PySR, LLM-SR, AI Feynman, FunSearch and SRBench. Look at them again with one question: **how does each one decide where to spend compute?** That is where this project differs.

## 8. Glossary

| Term | Meaning |
|---|---|
| Ablation | Removing or replacing one part to see what it contributes |
| Arm | One version being compared in an experiment |
| Bloat | Formulas growing without a real gain |
| Budget | How many evaluations a run may use |
| Closeness | How far the values of a formula are from the true function (NRMSE) |
| Ceiling | The best result possible on given data |
| Fingerprint | Features of the data measured before the search (phase 2) |
| Gate | The pass rule at the end of a phase |
| Hypothesis | A guessed family of laws, such as "power law" |
| Recovery | Finding the true formula, not just a close one |
| Residual | Data minus prediction: what the formula fails to explain |
| Seed (random) | A number that makes a random run repeatable |
| Seed (expression) | A starting formula given to a population |
| Skeleton | A formula with its constants replaced by `C` |
| Operator weight | How often the search picks an operator. Unlikely ones are 10 times rarer |

## More commands

Compare the ways of splitting the budget on development laws:

```bash
uv run python -m physlaw.phase4 final --seeds 1 2 --budget 5000 --jobs 4 --log try.jsonl
```

Try the network experiment on development laws:

```bash
uv run python -m physlaw.network_experiment run --seeds 1 2 --budget 5000 --jobs 4 --out try-network
```

It writes a report with the true function and both discovered equations for every law, plots, and the errors at 1,000 points. A run this small only shows that it works: a verdict needs at least 5 seeds.

Compare Adam, Gauss-Newton and Newton. `smooth`, `search` and `symmetry` are the other experiments:

```bash
uv run python -m physlaw.second_order race --seeds 1 2 --jobs 4 --log try-race.jsonl
```

Judge the equations of an old log again, for closeness and recovery:

```bash
uv run python -m physlaw.evaluation results/network/log.jsonl --by pipeline noise --out again.jsonl
```

Draw the chart of the README again from the saved logs:

```bash
uv run python -m physlaw.summary
```

**Please do not add `--final` to any command.** It runs the ten test laws, which are kept for single, planned runs.

## Where things are

| Path | Contents |
|---|---|
| `src/physlaw/population.py`, `fitness.py`, `fitting.py` | The search itself |
| `src/physlaw/families.py`, `portfolio.py`, `allocator.py` | The hypotheses and the shared budget |
| `src/physlaw/advice.py`, `llm.py`, `local.py` | Advice: the fixed rule, and clients for an LLM |
| `src/physlaw/recovery.py` | The check for the true law |
| `src/physlaw/editor.py`, `baselines.py` | Small formula edits, PySR and a small LLM-SR |
| `src/physlaw/network.py`, `function_error.py`, `plots.py`, `network_experiment.py` | The network experiment, its 1,000-point comparison and its plots |
| `src/physlaw/evaluation.py` | Closeness and recovery of every equation |
| `src/physlaw/curvature.py`, `symmetry.py`, `second_order.py`, `ceiling.py` | The experiments on derivatives |
| `src/physlaw/phase4.py`, `phase5.py` | The experiments that are ready to run |
| `src/physlaw/summary.py` | The chart in the README |
| `docs/research/` | Literature, novelty, direction, next experiments |
| `results/` | Output of the tests from phase 2 on, including failed ones |
