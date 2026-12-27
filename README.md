# PhysLaw-SR

Finding readable physical laws in numerical data with genetic programming.

Given points `(x, y)`, the search looks for a formula such as `4 / (1 + 20·exp(-1.5x))`, not a black-box model. Five searches run in parallel, each built around one hypothesis: exponential, power law, logarithmic, polynomial or logistic. They share one fixed budget of evaluations.

**The question:** can an LLM split that budget between the hypotheses better than a simple formula can? It would only give advice about the budget. It never writes equations, and fitness is the only judge.

**The answer so far:** splitting the budget well matters a lot, but no method tested here does it well.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/summary-dark.svg">
  <img alt="Share of runs that found the true law. Ten development laws: equal split 31%, right hypothesis favored 61%. Ten test laws: equal split 24%, equal split with own operators 29%, follow the scores 31%, scores plus a fixed rule 30%." src="docs/summary-light.svg">
</picture>

## What we learned

- **There is a lot to gain.** Favoring the right hypothesis finds the true law in 61% of runs, an equal split in 31%. In that test the right hypothesis is *given* to the search, so it is an upper limit, not a method.
- **Simple formulas do not get there.** Following the validation scores gains 2.5 points over an equal split with the same operators (95% interval 0.1 to 4.9). A fixed rule on top adds nothing.
- **A small local LLM did no better than guessing.** Qwen3.5-4B, with thinking turned off, named the right hypothesis in 20.1% of 320 questions. Chance is 20%.
- **Simple laws cannot test evolution.** On clean data, random formulas plus constant fitting solve four of five simple laws before evolution starts.

Pass rules and seeds were fixed before each test, and failed tests stay on record: [all results](docs/results.md).

**Not shown:** anything about larger LLMs, real measurements, more than one input variable, or how this compares with PySR and LLM-SR. This is a personal experiment, not a tool for real data.

## Try it

Needs [uv](https://docs.astral.sh/uv/) and Linux or macOS. Tested on Linux with Python 3.12, which uv picks by itself.

```bash
uv sync
uv run pytest
uv run python -m physlaw.gate --seeds 0 --budget 100000
```

The last command takes about a minute and prints the formulas it finds. At this small budget it usually misses the logistic law and ends with `FAIL`. More commands are in the [study guide](docs/study-guide.md#more-commands).

The same seed gives the same run on the same computer. Another processor can round the last digit differently, and then a single run can take another path. Four tests that compare whole runs bit for bit are skipped there.

## How it works

1. **Search.** Formulas are expression trees that evolve by crossover and mutation. Constants are fitted with nonlinear least squares.
2. **Fitness.** Accuracy and generalization, minus a penalty for size. Fitting, selection and reporting use separate parts of the data.
3. **Allocation.** The first round splits the budget equally. After that, each hypothesis gets the share `w = ε/k + (1 − ε)·softmax(s/τ + β·a)`, where `k` is the number of hypotheses, `s` is its score and `a` is advice between −1 and 1. The `ε` part guarantees that no hypothesis is ever dropped.
4. **Advice.** It comes from a fixed rule, or later from an LLM. Both see the shape of the data and of the remaining errors, but never the scores or the formulas.
5. **Recovery check.** A run counts only if SymPy simplifies the result to the true law, with constants within 1%.

Every prediction counts as one evaluation, including those used to fit constants, so methods are compared at equal cost.

## To do

Done:

- [x] Final test of phase 4: do scores, or scores plus the rule, beat an equal split? Scores barely, the rule adds nothing
- [x] Neural network experiment on the development laws, 5 seeds: inconclusive, no sign that it helps
- [x] Pilot: does the free local model name the right hypothesis more often than chance? No

Next:

- [ ] Formula edits: none, random, or chosen by the LLM. The pilot tested advice, not edits, but it is a warning for this model
- [ ] Comparison with the small LLM-SR
- [ ] Install PySR and compare with it at equal evaluations and at equal time
- [ ] Derivative matching: plan it as its own experiment

Dropped: tuning the LLM's budget advice. It depended on the pilot, and the pilot failed.

## Read more

- [Study guide](docs/study-guide.md): the concepts and a map of the code. Start here
- [Results](docs/results.md): every test, with links to the details
- [Design](docs/physlaw-sr-design.md): the architecture and the rules for each phase

## License

[MIT](LICENSE)
