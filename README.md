# PhysLaw-SR

Can what a neural network learns from data help to find the physical law behind it?

Given points `(x, y)`, the search looks for a readable formula such as `4 / (1 + 20·exp(-1.5x))`, using genetic programming. This project tests, one at a time, what could help that search:

| | Question | Answer so far |
|---|---|---|
| **Learned functions** | Does it help to search a network's smooth curve instead of the noisy points? | No sign of it: raw points found 68 of 400 laws, smoothed versions 55 to 59 |
| **Second derivatives** | Do they train the network better, make its curve better, or show symmetry? | Better training on clean data only. The rest gave no gain over simpler methods |
| **Derivatives in the search** | If the search knew the exact slope and curvature of the law, would it find more laws? | Not clearly: 82 of 400 laws against 60. The formulas are closer, though |
| **Shared budget** | Five searches run in parallel, one per hypothesis. Can scores, a rule or an LLM split the compute better than equally? | Knowing the right hypothesis helps a lot. Scores and a rule barely find it. An LLM has not been tested |

**This is a personal experiment with mostly negative results, and no new method.** Close earlier work exists for every idea: see the [literature review](docs/research/literature-review.md) and the [novelty assessment](docs/research/novelty-assessment.md).

## What we learned

**Networks and second derivatives** ([details](docs/second-order-plan.md#results))

- **How a small network is trained matters a lot, until there is noise.** At equal time on clean data, Gauss-Newton gets about 1,000 times closer to the truth than Adam. With 1% noise the difference is gone. Full Newton is no better than Gauss-Newton.
- **A penalty on f'' did not help** a network that already stops early. A plain smoothing spline is closer to the true values.
- **Symmetry does not need f''.** Removing a constant and a straight line from the values works as well.
- **Smoothing the data before the search showed no gain.** Raw points found 68 of 400 laws, a network 59, a network with a penalty on f'' 55, a spline 57. The differences are within the uncertainty.
- **Even perfect derivatives gave no clear gain** ([details](docs/true-derivatives-plan.md#result)). With the true f' and f'' the search found 5.5 points more laws, with an interval of −0.5 to +11.3. By the rule fixed in advance, the idea stops here. A gain at 3% noise is a hint, not a finding.

**Budget** ([details](docs/results.md))

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/summary-dark.svg">
  <img alt="Share of runs that found the true law. Ten development laws: equal split 31%, right hypothesis favored 61%. Ten test laws: equal split 24%, equal split with own operators 29%, follow the scores 31%, scores plus a fixed rule 30%." src="docs/summary-light.svg">
</picture>

- **There is a lot to gain.** Favoring the right hypothesis finds the true law in 61% of runs, an equal split in 31%. In that test the right hypothesis is *given*, so it is an upper limit, not a method.
- **Simple formulas do not get there.** Following the validation scores gains 2.5 points over an equal split with the same operators (95% interval 0.1 to 4.9). A fixed rule on top adds nothing.
- **A small local LLM did no better than guessing.** Qwen3.5-4B, with thinking turned off, named the right hypothesis in 20.1% of 320 questions. Chance is 20%.

**Measuring**

- **"Close" and "found" are two different answers.** In the final test, 65% of the runs that missed the law were still close to it inside the data. Only 22% stayed close beyond it. New experiments report [both](docs/evaluation.md), and the saved results of the main tests were judged again.

Pass rules and seeds were fixed before each test, and failed tests stay on record.

**Not shown:** anything about larger LLMs, real measurements, more than one input variable, or how this compares with PySR and other programs.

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
5. **Judging.** Two separate answers: how close the values are to the true function, and whether SymPy simplifies the formula to the true law, with constants within 1%.

Every prediction counts as one evaluation, including those used to fit constants, so methods are compared at equal cost.

## To do

Done:

- [x] Final test of phase 4: do scores, or scores plus the rule, beat an equal split? Scores barely, the rule adds nothing
- [x] Neural network experiment on the development laws, 5 seeds: inconclusive, no sign that it helps
- [x] Pilot: does the free local model name the right hypothesis more often than chance? No
- [x] Second derivatives: training, smoothness, symmetry
- [x] Literature review and novelty assessment
- [x] True derivatives in the fitness: no clear gain, so estimated ones are not tested

Next:

- [ ] Formula edits: none, random, or chosen by the LLM. The pilot tested advice, not edits, but it is a warning for this model
- [ ] Comparison with the small LLM-SR
- [ ] Install PySR and compare with it at equal evaluations and at equal time

Dropped: tuning the LLM's budget advice. It depended on the pilot, and the pilot failed.

## Read more

- [Study guide](docs/study-guide.md): the concepts and a map of the code. Start here
- [Paper](docs/paper/paper.pdf): the whole project in 10 pages, not peer reviewed
- [Results](docs/results.md): every test, with links to the details
- [Evaluation](docs/evaluation.md): closeness and recovery
- Research: [literature](docs/research/literature-review.md), [novelty](docs/research/novelty-assessment.md), [direction](docs/research/research-direction.md), [roadmap](docs/research/experimental-roadmap.md)
- [Design](docs/physlaw-sr-design.md): the architecture and the rules for each phase

## License

[MIT](LICENSE)
