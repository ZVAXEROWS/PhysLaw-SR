# PhysLaw-SR

Finding readable physical laws in numerical data with genetic programming.

Given points `(x, y)`, the search looks for a formula such as `4 / (1 + 20·exp(-1.5x))`, not a black-box model. Five searches evolve in parallel, each built around one hypothesis: exponential, power law, logarithmic, polynomial or logistic. They share one fixed budget of evaluations.

**Research question:** can an LLM split that budget between the hypotheses better than a simple formula can? The LLM would only give advice about budget. It never writes equations, and fitness is the only judge of a formula. A separate part, off by default, lets it pick small edits from a fixed list.

**Status:** personal experiment, in progress.

- **Shown:** on ten laws balanced across the hypotheses, giving more budget to the right hypothesis nearly doubles the number of laws found.
- **Shown:** the simple formulas do not get there. Following the validation scores gains only 2.5 points over an equal split, and a fixed rule on top adds nothing.
- **Open:** whether any method, including an LLM, can find the right hypothesis early enough.
- **No sign of it so far:** that an LLM can name the right hypothesis. A small free model on this computer was right in 20.1% of the questions, and chance is 20%.
- **Not tested:** larger models, or this one with thinking turned on. No LLM has allocated any budget yet.
- **Built, not measured:** small formula edits chosen by an LLM and the comparison with PySR and a small version of LLM-SR.

## Latest result: simple allocation helps very little

The final test of phase 4, run once: ten test laws that no method was tuned on, clean data and 1% noise, 70 seeds, 100,000 evaluations per run.

| How the budget is split | Laws recovered |
|---|---|
| Equal split, original operators | 342 of 1,400 (24.4%) |
| Equal split, each hypothesis prefers its own operators | 403 of 1,400 (28.8%) |
| Follow the validation scores | **438 of 1,400 (31.3%)** |
| Scores plus a fixed rule that reads the error patterns | 423 of 1,400 (30.2%) |

- **Scores against the equal split with own operators:** +2.5 points (95% interval 0.1 to 4.9). A win, but by the rule fixed in advance too small to matter.
- **Adding the rule to the scores:** −1.1 points (−3.1 to +1.0). No real difference.
- Neither result can be claimed for laws other than these ten.

Only 26% of the budget reached the right hypothesis when following the scores, against 20% for an equal split.

## Why it could still matter: the upper limit

Ten development laws, two per hypothesis, clean data and 1% noise, 100,000 evaluations per run, 320 runs per row:

| How the budget is split | Laws recovered |
|---|---|
| Right hypothesis favored from the start | **196 of 320 (61%)** |
| Power law always favored, the best fixed choice | 109 of 320 (34%) |
| Equal split, original operators | 99 of 320 (31%) |

Favoring the right hypothesis beats the equal split by **30 points** (95% interval 25 to 36) and the best fixed choice by **27 points** (22 to 33).

Three limits on what this means:

- In this test the right hypothesis is **given** to the search. It is an upper limit, not a working method.
- The laws were chosen to be hard for an equal split but solvable with the right hypothesis.
- Each search in the favored rows prefers its own operators. Part of the gain over the equal split may come from that.

**Finding the right hypothesis is the hard part.** Two methods were tuned on the same ten laws, 80 runs per setting:

| Method | Best setting recovers | Budget that reached the right hypothesis |
|---|---|---|
| Follow the validation scores | 37 of 80 | 29% |
| Scores plus a fixed rule that reads the error patterns | 35 of 80 | 27% |

An equal split gives 20%, and the favored split above gives 84%. These numbers come from tuning, so they are a little optimistic. The final test above is the fair comparison.

## All tests

Each test has its pass rule and seeds fixed before it runs. Failed tests stay on record.

| Test | Runs | Result |
|---|---|---|
| One population recovers five simple laws | 15 | **Pass:** 14 of 15 |
| Data fingerprint and domain constraints speed up the search | 320 | **Fail:** 0.66× evaluations, 97.5% interval 0.40 to 1.15 |
| The same parts on six harder laws | 336 | **Fail:** 1.10×, 0.91 to 1.34 |
| Favoring the right hypothesis beats an equal split | 720 | **Fail:** +5 points, 95% interval −3 to +14 |
| The same, when each hypothesis prefers its own operators | 1,200 | **Pass:** +12.5 points, +6 to +19 |
| The same, on ten laws balanced across the hypotheses | 1,920 | **Pass:** +30 points, +25 to +36 |
| Final test: do scores, or scores plus the rule, beat an equal split? | 6,160 | Scores: **win too small to matter**, +2.5 points, +0.1 to +4.9. Rule on top: **no difference**, −1.1, −3.1 to +1.0 |
| Does a small local LLM name the right hypothesis more often than chance? | 320 questions | **Fail:** 20.1%, chance is 20%. Difference +0.1 points, −5.8 to +5.9 |
| Do edits chosen by an LLM beat no edits, and random edits? | – | Not run |
| Comparison with PySR and a small LLM-SR | – | Not run |
| Does a neural network between the data and the search give equations closer to the true function? | 200 | **Inconclusive:** error 1.7× as large, 0.9× to 3.4×. Development laws only |

What the tests taught so far:

- **Simple laws cannot test evolution.** On clean data, random formulas plus constant fitting solve four of the five before evolution starts.
- **Hypotheses must really differ.** With the same operators everywhere, other searches often find a law before the "right" one does, and there is little left to allocate.
- **Early scores are a weak guide.** After the first round, the best score belongs to the right hypothesis in about 28% of runs. Chance is 20%.
- **So following scores is not enough.** In the final test it helped only on laws where the early scores pointed the right way.
- **A weak network makes the search worse.** In an earlier side experiment, searching a network's output recovered 33 of 75 laws, and searching the raw data 51 of 75. That network was undertrained. A better-trained version came closer but still showed no benefit: 32 of 100 laws against 38 of 100.
- **The small LLM did no better than guessing.** Qwen3.5-4B, asked the same question twice, named the same hypothesis only 41% of the time. On this computer it was only fast enough with its thinking turned off, so this says little about larger models. A test with a paid model was cancelled, because this project spends no money. [Details](docs/phase-4-local-pilot.md#result-fail)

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

## Limits

- One input variable, and synthetic data from known formulas. No real measurements yet.
- The comparison with other tools has not run. The PySR part is tested only with a stand-in, because PySR is not installed here.

## Run it

Needs Python 3.12 or newer and [uv](https://docs.astral.sh/uv/). The recovery check uses Unix signals, so it runs on Linux and macOS, not Windows.

```bash
uv sync
uv run pytest
uv run python -m physlaw.gate --seeds 0 --budget 100000
```

The last command takes about a minute or less and prints the formulas it finds. At this small budget it usually misses the logistic law and ends with `FAIL`. The recorded test used 500,000 evaluations.

To compare the ways of splitting the budget on development laws:

```bash
uv run python -m physlaw.phase4 final --seeds 1 2 --budget 5000 --jobs 4 --log try.jsonl
```

To try the network experiment on development laws:

```bash
uv run python -m physlaw.network_experiment run --seeds 1 2 --budget 5000 --jobs 4 --out try-network
```

It writes a report with the true function and both discovered equations for every law, plots, and the errors at 1,000 points. A run this small only shows that it works: a verdict needs at least 5 seeds.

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
| `src/physlaw/phase4.py`, `phase5.py` | The experiments that are ready to run |
| `results/` | Output of the tests from phase 2 on, including failed ones |

## Read more

- [Study guide](docs/study-guide.md): the concepts and a map of the code. Start here
- [Design](docs/physlaw-sr-design.md): the architecture and the rules for each phase
- [Final test](docs/phase-4-final-test.md): the rules fixed in advance, and the result
- [Network experiment](docs/network-experiment-plan.md): search the raw data, or the predictions of a neural network
- [Phase 5](docs/phase-5-plan.md): the editor, the comparison, and what to measure in which order
- [Network results](results/network/report.md): every law with its equations, errors and plots
- Results in detail: [phase 2](docs/phase-2-plan.md#gate-result-fail), [harder laws](docs/phase-2-hard-laws-test.md#result-fail), [phase 3](docs/phase-3-plan.md#gate-result-fail), [own operators](docs/phase-3-own-operators-test.md#result-pass), [balanced laws](docs/phase-4-plan.md#gate-a-result-pass), [tuning](docs/phase-4-plan.md#tuning-result), [local model pilot](docs/phase-4-local-pilot.md#result-fail)
