# Results

Every test of the project, including the failed ones. The short version is in the [README](../README.md).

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
- **The small LLM did no better than guessing.** Qwen3.5-4B, asked the same question twice, named the same hypothesis only 41% of the time. On this computer it was only fast enough with its thinking turned off, so this says little about larger models. A test with a paid model was cancelled, because this project spends no money. [Details](phase-4-local-pilot.md#result-fail)

## Final test: simple allocation helps very little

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

## More detail

[phase 2](phase-2-plan.md#gate-result-fail), [harder laws](phase-2-hard-laws-test.md#result-fail), [phase 3](phase-3-plan.md#gate-result-fail), [own operators](phase-3-own-operators-test.md#result-pass), [balanced laws](phase-4-plan.md#gate-a-result-pass), [tuning](phase-4-plan.md#tuning-result), [local model pilot](phase-4-local-pilot.md#result-fail)
