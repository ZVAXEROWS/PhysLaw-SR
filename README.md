# PhysLaw-SR

Finding readable physical laws in numerical data with genetic programming.

Given points `(x, y)`, the search looks for a formula such as `4 / (1 + 20·exp(-1.5x))`, not a black-box model. Five populations evolve in parallel, one per hypothesis: exponential, power law, logarithmic, polynomial and logistic. They share one fixed evaluation budget.

**Research question:** does it matter how that budget is split between hypotheses, and could an LLM split it better than a formula? The LLM would only advise on budget. It would never write equations, and fitness stays the only judge.

**Status:** personal research project, in progress. The search, the hypotheses and the budget allocator work. There is **no LLM in the code yet**: that phase starts only if the experiments show that allocation can matter.

## How it works

1. **Search.** Expression trees evolve by crossover and mutation. Constants are fitted with nonlinear least squares.
2. **Fitness.** Accuracy and generalization, minus a penalty for size. Separate splits are used for fitting, selection and reporting.
3. **Allocation.** In each round, every population gets a share of the budget: `w = ε/k + (1 − ε)·softmax(s/τ)`.
4. **Recovery check.** A run counts only if SymPy simplifies the result to the true law, with constants within 1%.

Every prediction counts as one evaluation, including those used to fit constants, so methods are compared at equal cost.

## Results so far

Each phase has a pass rule and seeds fixed before it runs. Failed tests stay on record.

| Test | Runs | Result |
|---|---|---|
| One population recovers five simple laws | 15 | **Pass:** 14 of 15 |
| Data fingerprint and domain constraints speed up the search | 320 | **Fail:** 0.66× evaluations, 97.5% interval 0.40 to 1.15 |
| The same parts on six harder laws | 336 | **Fail:** 1.10×, 0.91 to 1.34 |
| Favoring the correct hypothesis beats an equal split | 720 | **Fail:** +5 points recovery, 95% interval −3 to +14 |
| The same, when each hypothesis searches mostly with its own operators | 1,200 | **Pass:** +12.5 points, 95% interval +6 to +19 |

**What this shows so far**
- On clean data, random formulas plus constant fitting solve four of the five simple laws before evolution starts. They cannot test evolution.
- When all hypotheses share the same operators, they overlap: other populations often find a law before the "correct" one, which leaves little for allocation to gain.
- With their own operators, knowing the right hypothesis helps. The gain is measured against the stronger, original equal split. It is not general: on one of the four laws the result is worse.

The "correct" hypothesis is given to the search in these tests, so they show an upper limit, not a working allocator. Next: whether a formula or an LLM can reach part of that gain, on a set of laws balanced across the hypotheses.

## Run it

Needs Python 3.12 or newer and [uv](https://docs.astral.sh/uv/). The recovery check uses Unix signals, so it runs on Linux and macOS, not Windows.

```bash
uv sync
uv run pytest
uv run python -m physlaw.gate --seeds 0 --budget 100000
```

The last command takes about a minute and prints the formulas it finds. At this small budget it usually misses the logistic law and ends with `FAIL`. The recorded test used 500,000 evaluations.

## Read more

- [Design](docs/physlaw-sr-design.md): the architecture, the ablation and the rules for each phase
- [Study guide](docs/study-guide.md): the concepts and a map of the code
- Results in detail: [phase 2](docs/phase-2-plan.md#gate-result-fail), [harder laws](docs/phase-2-hard-laws-test.md#result-fail), [phase 3](docs/phase-3-plan.md#gate-result-fail), [own operators](docs/phase-3-own-operators-test.md#result-pass)
