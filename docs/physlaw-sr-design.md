# PhysLaw-SR design

Status: approved, for one input variable. Items marked **[call]** were proposed by Claude and accepted with the design.

## 1. Intent

PhysLaw-SR looks for readable laws in numerical data.

**Research question:** can what a neural network learns from data, above all mathematical properties such as its first and second derivatives, help to discover a readable physical law?

This was the reason to start the project. For a long time the documents spoke only about the second question below, because that was the part being built.

Everything shares one pipeline. Extra information can enter at three places:

```
data → [1. learn a smooth function] → [2. measure its properties] → [3. split the budget] → search → judge
          network, spline                f', f'', symmetry            scores, rule, LLM
```

| Strand | Question | Where |
|---|---|---|
| Learned functions | Does a network between data and search help? How should it be trained? | [Network experiment](network-experiment-plan.md), [second derivatives](second-order-plan.md) (B1, B2 smoothness) |
| Mathematical properties | Do derivatives and symmetry tell which law it is? | [Phase 2](phase-2-plan.md), [second derivatives](second-order-plan.md) (B2 symmetry) |
| Allocation | Does LLM reasoning allocate compute between hypotheses better than a formula does? | Phases 3 and 4, sections 2 to 4 below |

What was tested and what was not is in the [roadmap](research/experimental-roadmap.md).

**The same search underneath:** several genetic programming populations run in parallel, each seeded around one hypothesis: exponential, power law, logarithmic, polynomial, logistic.

**Two answers for every result:** how close the values are, and whether it is the true law. See [evaluation](evaluation.md).

**Goals**
- For each strand, an experiment with a control that can prove the idea useful *or* useless.
- One idea is never closed because a different one failed.
- A working six-layer system.
- An ablation that can prove the LLM allocator useful *or* useless.
- A fair comparison with PySR and LLM-SR.

**Non-goals**
- LLM-written equations.
- A general-purpose SR library.
- Tasks with several input variables.

**This fails if** the LLM affects fitness, proposes full equations, or gets credit for gains that come from something else.

## 2. Budget allocation

### Approaches considered

| Approach | For | Against |
|---|---|---|
| Softmax only | Cheap, reproducible | Sees only scores; removes the main contribution |
| LLM weights only | Uses residual structure | No fallback when advice is bad |
| **Combined (proposed)** | Uses both; the other two are special cases | One more parameter, `β` |

### Rule

    w_i = ε/k + (1 − ε) · softmax(s_i/τ + β·a_i)

- `s_i`: best validation fitness in population i, z-scored across populations. Fitness is bounded to [0, 1] first, so one broken population weakens the score gaps but cannot erase them. The standard deviation has a lower bound, so tiny differences are not inflated. A population with no valid individual gets the lowest score of the others; if all are empty, use uniform weights. **[call]**
- `a_i ∈ [−1, 1]`: LLM advice.
- `ε`: budget floor. `τ`: softmax temperature. `β`: advice strength.
- `β` only matters relative to `τ`. With k = 5 and one clear leader, full opposing advice overturns it only if `β·τ > 1.25`. The tuning range must cross that point, or Combined behaves like Softmax by construction.

Each round has a fixed evaluation budget, split by `w_i`. Population size stays fixed; more budget means more evolution steps. Evolution is steady-state (a few individuals per step), and unspent budget carries over, so a population at the floor still evolves. **[call]**

### LLM input and output

- **Input:** residual summaries from the train split, divided by the residuals' own spread so they show shape and not fit quality, constraint violations, fingerprint, hypothesis names. Variables are anonymous.
- **Not in the input:** fitness scores or ranks. Otherwise the LLM could repeat `s_i`, which only sharpens the softmax and looks like reasoning. Residual shape can still hint at fit quality, so check the logged correlation below. **[call]**
- **Output:** JSON with `a_i` and a short reason per hypothesis.
- **Invalid output:** after one retry, set all `a_i = 0`. The Combined arm then equals Softmax for that round. **[call]**

Log every prompt, response, `s_i`, `a_i` and `w_i`. Also log the correlation between `a_i` and `s_i`.

## 3. The six layers

1. **Fingerprint.** f', f'', FFT and log-log features. Smooth before differentiating, because noise ruins raw f''.
2. **Search space.** Builds operator weights from the fingerprint. Unlikely operators become 10 times rarer but are never removed, since a wrongly removed operator makes the law unreachable. It logs the reason for each weight. The weights are shared, but each population always keeps full weight on the operators that define its family, so k stays constant across tasks. **[call]** **Off by default:** it showed no measurable gain in [phase 2](phase-2-hard-laws-test.md#result-fail).
3. **Constraints.** Hard rejection for broken domain laws, checked on a numeric grid. Constraints come from the task definition, never from the LLM. **[call]** **Off by default:** it showed no measurable gain in [phase 2](phase-2-hard-laws-test.md#result-fail).
4. **Evolution.** k populations plus the allocator. No migration between populations in the main ablation. **[call]**
5. **Structural editor.** The LLM picks from a fixed list: replace an operator, wrap a node, delete a subtree, insert a small subtree. Code validates and applies the edit, then normal fitness judges it. An insert is capped below the size of the smallest target law, and total LLM-inserted nodes are capped per lineage, so repeated edits cannot assemble a full equation. **[call]**
6. **Fitness.** Accuracy + PhysicsScore + Generalization + Simplicity. PhysicsScore covers soft preferences only; hard violations never reach it. **[call]**

### Hypothesis drift

A population seeded as "polynomial" can evolve into an exponential. Its label then means nothing, and neither does advice about it. **[call]** Re-inject a few individuals from the seed family each round, and log how often the best expression has left its family. Do not ban drift, because composite laws need it.

### Complexity penalty

- Inside genetic programming: `λ(t) = λ₀·e^(−kt)`, where `t` is the fraction of the *total* budget used, so all populations share one schedule. This decay `k` is not the population count `k`; use separate names in code.
- For `s_i` and final selection: a fixed λ. Decay would favor bloat late and make scores drift between rounds.

### Data splits

| Split | Used for |
|---|---|
| Train | Fitting constants, Accuracy |
| Inner holdout | Generalization term |
| Validation | `s_i`, final selection |
| Test, including extrapolation | Reporting only |

## 4. Ablation

All arms share the same total evaluation budget, tasks, seeds and initial populations. Constant fitting and constraint checks count as evaluations. LLM cost is reported separately.

| Arm | Setting | Tests |
|---|---|---|
| Uniform | `w_i = 1/k` | Does allocation matter? |
| Softmax | `β = 0` | Is a formula enough? |
| LLM only | drop `s_i` | Is advice enough alone? |
| Combined | full rule | Main claim |
| Shuffled | Combined, `a_i` permuted across hypotheses; one random permutation per run | Does it matter which hypothesis gets the advice? |
| Rule advice | Combined, but a fixed rule computes `a_i` from the same inputs | Is it LLM reasoning, or just the extra information? |

**Rules**
- Layer 5 is off in every arm.
- Write and freeze the advice rule before any LLM run. Example: favor the family whose transformed data is closest to a straight line. **[call]**
- Shuffled reuses Combined's `τ`, `ε` and `β`. Tuning it separately would push `β` to 0 and turn it into Softmax.
- Tune `τ`, `ε` and `β` on development tasks only, with equal effort for every arm except Shuffled. A badly tuned Softmax would hand Combined a false win.
- Main metric (as run in phase 4): recovery rate, meaning symbolic equivalence after simplification, with a tolerance on constants.
- Other metrics: evaluations to recovery, test error, extrapolation error, complexity.

**Main claim holds only if** Combined beats Softmax, Shuffled and Rule advice on recovery rate.

It is tested on the four in-family task groups below, pooled with equal weight per group and paired by task and seed. **[call]** Laws outside the hypotheses are reported but not pooled.

Each comparison uses a confidence interval on the paired difference and a margin `δ`, set before any test task is run:

| Interval | Verdict |
|---|---|
| Above 0 | Win (if also inside ±δ, too small to matter) |
| Below 0 | Loss |
| Contains 0, inside ±δ | Equivalent (≈) |
| Anything else | Inconclusive; do not add seeds after seeing results |

| Result | Reading |
|---|---|
| Softmax ≈ Uniform | Allocation does not matter on these tasks |
| Combined ≈ Softmax | LLM advice adds nothing |
| Combined ≈ Shuffled | Any gain is from perturbation, not from correct advice |
| Combined ≈ Rule advice | The gain comes from the extra information; the LLM is not needed |
| LLM only ≥ Combined | `s_i` is a poor signal |

### Tasks

- Simple laws, one per hypothesis.
- Noisy versions.
- Composite laws, such as exponential × power law.
- Misleading early fitness: a wrong family fits well at first. The LLM has the most room to help here.
- Laws outside all five hypotheses, to see how the system fails.

Report each group separately. Keep development and test tasks apart.

## 5. Phases

Each phase starts only when the previous gate passes.

| Phase | Build | Gate |
|---|---|---|
| 1 | Genetic programming core, fitness, data splits, synthetic tasks, evaluation counter | One population recovers the simple laws |
| 2 | Fingerprint, operator weights, constraints | Fewer evaluations to recovery than phase 1 on simple laws, or better recovery on noisy ones, with no operator ever removed |
| 3 | Parallel populations, Uniform and Softmax | On development tasks, an oracle that favors the correct family beats Uniform, so allocation has room to help. Report Softmax vs Uniform either way; it is a result, not a gate |
| 4 | LLM allocator, rule advice, all six arms | Every main-claim comparison has a verdict from the table in section 4; any verdict passes |
| 5 | Structural editor, then PySR and LLM-SR | Edits tested on/off separately; baselines run on the same one-variable tasks |

In phase 5, compare with PySR at equal evaluations and equal wall time. Compare with LLM-SR at equal evaluations, and report LLM tokens for both. Also report PhysLaw-SR with constraints off, because the baselines do not get that information.

If phase 4 is negative or inconclusive, report it. Do not turn on layer 5 to rescue the claim.

## 6. Left to the builder

- **[call]** Python with NumPy, SciPy and SymPy.
- Module layout, genetic programming operator rates, tree limits, smoothing method.
- LLM provider and model: one config value, fixed within an experiment.

Not set yet: schedule, number of seeds, LLM call budget.
