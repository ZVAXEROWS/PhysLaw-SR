# Phase 4: LLM Allocator Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

Status: **stages A and B done: balance gate PASS, rule frozen, Softmax and Rule tuned. The stage C client is built, reviewed and fixed. The paid pilot is cancelled: this is a self-experiment and nothing will be paid. Stage D as planned needs paid calls, so it is cancelled too. A free pilot with a local model was built and then skipped. No LLM gave advice on any pilot question. The LLM arms can now run with the local model ([phase-5-plan.md](phase-5-plan.md), part 1), but they are not tuned and have not run. The final test without an LLM is planned in [phase-4-final-test.md](phase-4-final-test.md).**

**Goal:** Find out whether LLM advice splits the budget between hypotheses better than a formula does.

**Architecture:** Four stages, each with a stop point. A: a balanced set of laws. B: all arms that need no LLM. C: a small paid pilot. D: tuning and the final test on laws nothing has been tuned on. `advice.py` builds the shared input and the rule advice, `llm.py` asks the model and records every answer, `phase4.py` runs the arms.

**Tech Stack:** Python, NumPy, SciPy, SymPy, pytest, uv. New, only for the LLM: the official `anthropic` package, as an optional dependency.

**Spec:** `docs/physlaw-sr-design.md`, sections 2 and 4

## What earlier results mean for this phase

- With own operators, Oracle beats the best equal split by 0.125 (+0.056 to +0.194). That is roughly the most an allocator could gain on those laws.
- Those laws lean toward the exponential family, so "always exponential" would look clever.
- **Scores are a weak guide early.** In the saved `uniform_own` runs, the best-scoring family after round 1 was the correct one in 9% to 34% of runs, depending on the law. Chance is 20%. This is where advice could help.

## Stages and stop points

| Stage | Builds | LLM cost | Goes on only if |
|---|---|---|---|
| A. Balanced laws | Screening, and a test that room exists on the new set | None | The stage A gate passes, and you approve |
| B. Arms without LLM | Rule advice, all allocation arms, tuning of Softmax and Rule | None | Rule advice is frozen and committed |
| C. LLM pilot | LLM client, about 350 calls | A few dollars | You approve the spending first; then the pilot shows signal |
| D. Final test | Tuning of the LLM arms, then the ablation | Most of the cost | You approve the cost measured in stage C |

## Decisions to approve

1. **Families keep their own operators,** as in the test that passed.
2. **Pool by hypothesis, not by task group.** The design pools four task groups. Simple laws are solved while filling, so they cannot show allocation. Instead: ten test laws, two per family, equal weight, on clean data and 1% noise. This **changes the design**, section 4.
3. **Advice twice per run, at the start of rounds 2 and 5,** and kept in between. The design implies every round. Twice costs far less, and round 1 has nothing to report. In round 1 every arm splits equally.
4. **Two Uniform arms:** today's families and own operators. Beating only the weaker one would repeat the mistake the safeguard caught.
5. **`δ = 0.05`:** a recovery difference below 5 points counts as too small to matter.
6. **Model: `claude-opus-5-6`,** effort `medium`, one fixed choice for the whole phase. A cheaper model would cost much less, but a negative result would then say less about LLMs.

## Stage A: balanced laws

A law belongs to a family when it contains that family's core shape and no other family's, except lines and powers `x·x`, which any law may use.

| Family | Candidates, in fixed order |
|---|---|
| Exponential | `3e^(−0.4x) − 3e^(−2x)` †, `4e^(−x) + 0.5x` †, `3e^(−0.5(x−2.5)²)` †, `2e^(0.3x) − 3x`, `4x·e^(−0.7x)`, `5e^(−0.8x) + 0.1x²`, `4 − 3e^(−0.5x²)` |
| Power | `4x^0.5 − 0.8x`, `3x^(−0.6) + 0.5x`, `6x^1.3/(3 + x^1.3)`, `5/(1 + x^1.5)`, `x^2.4 − 3x^1.5`, `5 − 3x^(−0.7)` |
| Logarithmic | `0.5x² + 3·log(x)` †, `4·log(x) − x`, `2·log(x)² + x`, `5·log(x)/(1 + x)`, `3·log(1 + x²)`, `(x − 3)·log(x)` |
| Polynomial | `0.2x³ − 1.5x² + 3x`, `0.3x²(x − 5) + 2`, `0.05x⁴ − x² + 3`, `0.3(x−1)(x−3)(x−5)`, `0.2(x² − 4)(x − 3)`, `0.1x³ − x + 2` |
| Logistic | `3/(1 + 15e^(−2x)) + 0.4x`, `5/(1 + 30e^(−1.2x)) − 0.1x²`, `2x/(1 + 10e^(−x))`, `1 + 4/(1 + 0.02e^(1.5x))`, `6/(2 + 9e^(−1.8x)) + 1`, `x²/(1 + 0.05e^(1.3x))` |

† Used in earlier phases, so it can only be a development law.

**Screening,** 8 seeds (6000–6007). Keep a law when all hold:

1. The recovery check recognizes the law itself.
2. At 1% noise the correct formula pins its constants within 1% in at least 4 of 8 runs.
3. Clean data, equal split: at most 2 of 8 recovered in round 1, and at most 6 of 8 overall.
4. Clean data, correct family favored: at least 2 of 8 recovered.

The rules never compare Oracle with Uniform, so laws are not chosen for showing a gain.

**Split:** per family, the first two kept laws are **development** laws and the next two that are allowed are **test** laws. Test laws are then not run again until stage D. If a family has fewer than four, stop and bring new candidates to you.

### Screening result: stopped, four families are short

Seeds 6000–6007, 496 runs, none undecided. Full table: `results/phase-4-screening.txt`.

| Family | Kept | Needed | Missing test laws |
|---|---|---|---|
| Exponential | 6 of 7 | 4 | 0 |
| Power | 3 of 6 | 4 | 1 |
| Logarithmic | 3 of 6 | 4 | 1 |
| Polynomial | 3 of 6 | 4 | 1 |
| Logistic | 2 of 6 | 4 | 2 |

- The ten **development laws are settled** (`BALANCED_DEV`), because each family has its first two. Only test laws are missing.
- Logistic laws failed mostly because 1% noise hides their constants: four of six got 0 of 8 with the correct formula.
- The other dropped laws were mostly too easy: the equal split already solved 7 or 8 of 8.

### Second candidate list (approved, screened)

Added after the kept laws, in this order, with the same rules, seeds and budget: 15 laws, 240 runs. Laws already kept or dropped are not run again, so the development laws cannot change.

| Family | New candidates |
|---|---|
| Power | `4x/(2 + x^1.6)`, `0.5x^1.5(5 − x)`, `2x^0.6 + 3x^(−1.4)`, `0.4x^2.3 − x` |
| Logarithmic | `4·log(x)/(2 + x²)`, `2·log(x)/x + x`, `x·log(x) − 2x + 3` |
| Polynomial | `0.05x⁴ − 0.3x³ + 2`, `0.2x²(4 − x) + x`, `0.02x⁵ − 0.4x³ + 3x` |
| Logistic | `8/(x + 12e^(−1.5x))`, `8/(x² + 12e^(−x))`, `6/(1 + x + 0.1e^x)`, `(6 − x)/(1 + 15e^(−2x))`, `4x/(1 + 0.05e^(1.2x))` |

They were chosen without any search. Each was checked only for rules 1 and 2, on seeds 9900–9923, and more laws were tried than are listed. Laws with the same form as a development law were left out, except the last logistic one, which is there as a reserve. Several logistic laws have `x` in the denominator beside the exponential, so "logistic" here means a fraction with an exponential in its denominator, as in the code.

If a family is still short after this, stop again.

### Second screening result: every family is filled

240 runs, none undecided; 9 of 15 kept. Full table: `results/phase-4-screening-2.txt`.

| Family | Development | Test (not run again until stage D) |
|---|---|---|
| Exponential | `3e^(−0.4x) − 3e^(−2x)`, `4e^(−x) + 0.5x` | `2e^(0.3x) − 3x`, `5e^(−0.8x) + 0.1x²` |
| Power | `3x^(−0.6) + 0.5x`, `5/(1 + x^1.5)` | `x^2.4 − 3x^1.5`, `4x/(2 + x^1.6)` |
| Logarithmic | `0.5x² + 3·log(x)`, `2·log(x)² + x` | `5·log(x)/(1 + x)`, `4·log(x)/(2 + x²)` |
| Polynomial | `0.2x³ − 1.5x² + 3x`, `0.05x⁴ − x² + 3` | `0.3(x−1)(x−3)(x−5)`, `0.05x⁴ − 0.3x³ + 2` |
| Logistic | `2x/(1 + 10e^(−x))`, `x²/(1 + 0.05e^(1.3x))` | `8/(x + 12e^(−1.5x))`, `4x/(1 + 0.05e^(1.2x))` |

The last logistic test law has the same form as the first logistic development law, with other constants, so it is less new than the others.

**Gate A,** development laws, seeds 6100–6115, clean and 1% noise, 100,000 evaluations: today's Uniform, plus own operators with each of the five families favored on every law. 1,920 runs, about 65 minutes.

PASS when both 95% intervals are entirely above 0:

| Comparison | What it rules out |
|---|---|
| Oracle − today's Uniform | No room on the balanced set |
| Oracle − the best single family favored everywhere | A constant answer is as good as knowing the law |

On FAIL, stop and report. No LLM is called.

Fixed after the review and before the run:

- **Undecided runs** count as misses. If there are any, the verdict stays provisional until those formulas are checked again from the log without the time limit.
- **What PASS does not show:** that the right family beats an equal split with own operators. The gate has no such arm.
- If the command crashes for a technical reason, it is run again with the same seeds, and this is recorded here.

### Gate A result: PASS

1,920 runs, none undecided, no crash, run once with the code of commit `93c9484`:

`python -m physlaw.balance --seeds 6100 ... 6115 --budget 100000 --jobs 8 --log balance.jsonl`

Files: `results/phase-4-balance.txt`, `results/phase-4-balance.jsonl`.

| Split | Recovered of 320 |
|---|---|
| Oracle (own family favored) | 196 (61%) |
| Power favored everywhere, the best constant | 109 (34%) |
| Today's Uniform | 99 (31%) |

| Comparison | Difference | 95% interval |
|---|---|---|
| Oracle − today's Uniform | +0.303 | +0.247 to +0.362 |
| Oracle − power everywhere | +0.272 | +0.219 to +0.325 |

A separate calculation from the log, without the gate code, gives the same differences and nearly the same intervals. The lower bounds also stay above 0 for clean and noisy data alone, for each of the other four constants, and when whole seeds are resampled.

How to read it:

- **It shows** that knowing the right family is worth a lot on this set, and that no constant answer replaces it.
- **It does not show** that an allocator can find the right family. The Oracle is told the answer, and uses it from round 1. Every stage B arm splits round 1 equally, so none can reach the full gain.
- **It is measured on development laws** that were screened to be hard for an equal split but solvable with the right family. The size may differ on the test laws.
- **It has no equal split with own operators,** so part of the gain over today's Uniform may come from the operators. Stage B has that arm.
- `logistic_times_x` shows no gain over today's Uniform (−0.031). The other nine laws do.

## Stage B: arms that need no LLM

| Arm | Weights from round 2 on |
|---|---|
| `uniform` | Equal, today's families |
| `uniform_own` | Equal, own operators |
| `softmax` | `s/τ` |
| `llm_only` | `β·a` |
| `combined` | `s/τ + β·a` |
| `shuffled` | Combined, with `a` permuted across families; one random permutation per run |
| `rule` | Combined, with `a` from the rule below |

All arms from `uniform_own` down use own operators, share data and seeds, and are identical through round 1.

**What the advice sees,** the same for the LLM and the rule. Train split only:

- the five family names
- per family, the residuals of its best formula, divided by their own spread: 12 averages from low to high `x`, the correlation between neighbors, and the number of sign changes
- the fingerprint numbers: direction, both straightness misfits, log-log slope, curvature spread, and "unclear" when it is

**Not included:** fitness, ranks, error sizes, formulas, constants, `y` values, evaluations spent, round number, or law name.

**Rule advice.** `r_i` is the correlation between neighboring residuals of family i, cut to [0, 1]. High means the formula missed some structure. `a_i = 1 − 2·(r_i − min r)/(max r − min r)`, or all zeros when the range is below 0.1. A family with no formula gets the lowest advice. It is committed before any LLM call and not changed afterwards.

**Tuning,** development laws, seeds 6200–6203, 6 settings per arm:

| Arm | Settings |
|---|---|
| Softmax | `τ` in {0.25, 0.5, 1} × `ε` in {0.2, 0.4} |
| Rule, Combined | Softmax's best `τ`; `β·τ` in {0.75, 1.5, 3} × `ε` in {0.2, 0.4} |
| LLM only | `β` in {1, 2, 4} × `ε` in {0.2, 0.4} |

Highest pooled recovery wins. On a tie, take the larger `ε`, then the larger `τ`, then the smaller `β`. Shuffled reuses Combined's setting, as the design requires. `β·τ` crosses 1.25, the point where advice can overturn a clear leader.

### Tuning result

960 runs with the code of commit `512a30e`, none undecided. The rule was committed first, in `af762f0`. Recovered of 80 runs:

| Softmax | `ε` = 0.2 | `ε` = 0.4 |
|---|---|---|
| `τ` = 0.25 | 34 | **37** |
| `τ` = 0.5 | 32 | 36 |
| `τ` = 1 | 32 | 33 |

| Rule, `τ` = 0.25 | `ε` = 0.2 | `ε` = 0.4 |
|---|---|---|
| `β·τ` = 0.75 | 30 | 33 |
| `β·τ` = 1.5 | 30 | **35** |
| `β·τ` = 3 | 31 | 34 |

**Fixed for stage D:** Softmax `ε = 0.4, τ = 0.25`; Rule `ε = 0.4, τ = 0.25, β = 6`. They are in `TUNED`. LLM only and Combined are tuned in stage D; Combined uses `τ = 0.25`.

How to read it:

- **The settings are close.** With 80 runs each, gaps of a few runs are mostly chance, and 37 against 35 does not show that Softmax beats Rule. The best of six is also a little too optimistic.
- **The larger floor won in all six pairs.** It spreads the budget more evenly, so the scores are followed with caution. It is also the edge of the grid, as is `τ = 0.25`. The grid is not extended, because it was fixed in advance and every arm gets six settings.
- **Little of the budget reaches the right family:** 29% with the chosen Softmax and 27% with the chosen Rule. An equal split gives 20%, the Oracle 84%.
- **The rule is a weak advisor.** At round 2 its highest advice names the right family in 27% of 80 cases (95% interval 20% to 35%, chance 20%). The best score does so in 28% (16% to 39%). The rule gives no advice in 22 of the 80. This was looked at after tuning, and the rule stays as it is.
- **Not measured here:** both equal splits. These seeds do not show whether Softmax or Rule beats them.

All 960 logged advice vectors were recalculated separately from the logged evidence, with no mismatch. Files: `results/phase-4-tune-softmax.*`, `results/phase-4-tune-rule.*`.

Choices the plan left open, fixed before tuning:

- Residual spread and neighbor correlation are taken around zero, so a constant offset counts as structure.
- Reading residuals for the advice is not charged to the budget: 10 predictions of 100,000. Otherwise Combined with zero advice would not equal Softmax run for run.
- `final` uses development laws, as a rehearsal, unless `--final` is given.

## Stage C: LLM pilot

**The question:** does the advice name the correct family more often than chance? If not, the full test could only cost money.

- Take snapshots from `uniform_own` runs on the development laws, seeds 6300–6307, clean and 1% noise, at the start of rounds 2 and 5: 320 snapshots, one call each.
- Ask 32 of them a second time, to see how stable the answers are.
- **Accuracy** is how often the highest advice goes to the correct family. Ties are split.

**Go on only if** the 95% interval of accuracy − 20% is entirely above 0, with both laws and seeds resampled. (Changed from seeds only, approved after the review and before any pilot data.) The set is balanced, so any constant answer scores exactly 20%.

Also reported, without deciding anything: accuracy of the rule and of the best score, the correlation between `a` and `s`, accuracy per family, and the cost per call.

There is one prompt and no second version. If the pilot fails, the result is: *from this input, this model showed no signal about the right hypothesis.*

**System prompt**

```text
You advise a symbolic regression search. Five searches look for a formula
y = f(x), each built around one hypothesis: exponential, power, logarithmic,
polynomial, logistic. The true formula may combine a hypothesis with simple
terms such as a line or a square.

You get measurements of the data and, for each hypothesis, the shape of what
its best formula so far fails to explain. Residuals are divided by their own
spread, so their size says nothing about how good a formula is. Structure in
them means something is still missing. Residuals that look like noise mean
little is missing.

For each hypothesis, say whether it deserves more or less computing time.
Give advice from -1 (much less) to 1 (much more), and 0 when you cannot tell.
Judge which hypothesis can lead to the true formula, not only which one looks
best now. Do not propose a formula.
```

**Answer:** JSON with one entry per family: `advice` (number) and `reason` (one short sentence).

**Rules for calls**
- The model, effort, prompt and answer format are fixed in one config value and saved with every record.
- Every request, answer, stop reason and token count is written to a JSONL file. An identical request is answered from that file and not asked again. The current models have no temperature setting, so this file is what makes a run repeatable.
- Bad output (invalid JSON, a missing family, a value outside [−1, 1], a refusal, a schema failure) gets one retry. After that all `a_i = 0`, and this is counted and reported.
- **A network, rate-limit or server error is not bad output.** After the package's own retries the run stops and can be resumed. Otherwise an outage would silently turn Combined into Softmax.
- No automatic switch to another model, because that would mix two advisors.
- A spending cap in dollars is required on the command line. Reaching it stops the run.
- Only synthetic, anonymous numbers are sent. This model requires that the provider may keep requests for 30 days.
- You sign in yourself. No key is ever written to the repository, a log or this chat.

### Built and reviewed, not run

**Cancelled before any call, because of cost.** This is not a negative result: whether LLM advice helps was not tested. A free pilot with a model on this computer was built, tried on five throwaway questions and then skipped: [phase-4-local-pilot.md](phase-4-local-pilot.md).

`llm.py` is the client and `pilot.py` the command. It is tested only with fake clients, and with the official package on a transport that has no network. Nothing was sent to the model.

`python -m physlaw.pilot --seeds 6300 ... 6307 --jobs 8 --cap DOLLARS --record FILE --log FILE`

`--dry-run` shows the exact text of a question and sends nothing.

Choices the plan left open:

- **The question** explains each number in one line, then gives the numbers as JSON.
- **The answer** is one object per family, reason first, number last. The documentation warns that lists can end early when each item ends in long text.
- **Token limit** 16,000 per answer, including the model's thinking.
- **Cap:** before each call, its highest possible price (about $0.34) must still fit. Calls in flight and earlier runs in the same record count too.
- **Retries:** a busy or unreachable service is tried 5 times. After a connection is lost in the middle of a call, nobody knows whether it was billed. The run then stops, and that call counts at its highest price.
- **No fallback model,** although the documentation suggests one: it would mix two advisors.

One fresh review of stages B and C found nothing critical and three important problems:

| Finding | Status |
|---|---|
| The package's own retries were not counted, so spending could pass the cap | Fixed: they are switched off, and every try is recorded |
| Some errors were reported as "sign in first, nothing was sent", even after a paid answer | Fixed |
| The pass rule can be passed by luck, see below | Fixed: the stricter rule was approved |

Also fixed: the reported correlation uses `s` as the design defines it, and tests now pin the verdict and the 95% level.

**Why the pass rule changed.** The first version resampled seeds but kept the ten laws. An advisor that ties each law to one family for a wrong reason is then right on some laws by luck. Simulated chance to pass:

| Advisor | Seeds only (before) | Laws and seeds (now) |
|---|---|---|
| Random answers | 3% | 0.2% |
| One random fixed family per law | 33% | 0.2% |
| Accuracy 30%, spread between laws 0.2 | 81% | 31% |
| Accuracy 40%, spread 0.2 | 99% | 86% |
| Accuracy 40%, spread 0.3 | 96% | 60% |
| Accuracy 50%, spread 0.3 | 100% | 91% |

The stricter rule asks whether the signal would hold for other laws, but it misses a weak advisor more often. The verdict uses laws and seeds. The seeds-only interval is printed for information and decides nothing.

## Stage D: final test

**Replaced by [phase-4-final-test.md](phase-4-final-test.md),** which has no LLM arms. The text below is the original plan and stays as a record.

First tune LLM only and Combined, on the same seeds and with the same number of settings as in stage B. Commit all settings, then run once:

| Setting | Value |
|---|---|
| Laws | Ten test laws, two per family. Hill is reported, not pooled |
| Arms | All seven |
| Noise | 0 and 1%, averaged per law and seed |
| Budget | 100,000 evaluations |
| Seeds | 7000 to 7039 (40) |
| Total | 6,160 runs, about 3.5 hours plus waiting for answers |

**Main claim holds only if** Combined beats Softmax, Shuffled **and** Rule advice: each 95% interval entirely above 0. The verdict table in section 4 of the design applies to each comparison, with `δ = 0.05`.

**Useful in practice** is a separate statement. It needs Combined to beat today's Uniform as well.

**How sure can it be?** Calculated from the spread in the saved logs, with ten laws and 40 seeds:

| True difference | Chance to confirm one comparison |
|---|---|
| 0.05 | 66% |
| 0.06 | 81% |
| 0.08 | 97% |

If there is no true difference, the chance to conclude "equivalent" is only about 32%. Otherwise the verdict is "inconclusive". No seeds are added after the results are seen. Any verdict ends the phase, as the design says, and layer 5 is not used to rescue the claim.

Reported as well: evaluations to recovery, test and extrapolation error, formula size, results per family, the correlation of `a` and `s`, and failed answers. Laws with **misleading early fitness** are reported separately: those where, in `uniform_own`, the best score after round 1 belongs to the correct family in fewer than 20% of runs.

## Cost estimate

| | Calls, at most |
|---|---|
| Pilot | 352 |
| Tuning: 80 shared first calls, then 12 settings × 80 | 1,040 |
| Final: 880 shared first calls, then 3 arms × 880 | 3,520 |
| **Total** | **about 4,900** |

The three LLM arms are identical until the first advice, so they share that answer.

At $4 per million input tokens and $20 per million output tokens, with about 1,500 input and 300 to 1,500 output tokens per call, the total is **about $60 to $180**. The token counts are a guess, including the model's thinking. The pilot measures them, for about $4 to $13, before you approve the rest. Check the price again before the pilot. API usage is billed separately from this app.

## Global Constraints

- One input variable. The LLM never sees fitness, never writes or sees a formula, and never affects fitness.
- Validation fitness is used for `s_i`. Test data is for reporting only.
- With advice off, `Portfolio` and the phase 3 command behave exactly as now.
- All randomness comes from a passed generator. The permutation in Shuffled uses its own stream, `[seed, 2]`.
- Tests never call the real API. They use a fake client.
- Long runs write to memory-backed storage first.
- Stage files by name. Never `git add -A`.

## Review Focus

1. Anything in the advice input that reveals fit quality directly: check the exact text sent (Task 3).
2. A family with no formula, or residuals that are all zero: valid input, no NaN (Task 3).
3. A bad answer against a failed connection: zeros for the first, stop for the second (Task 5).
4. A run stopped halfway and resumed: same result, and nothing paid twice (Task 5).
5. Test laws or their results used before stage D: the command refuses them without `--final` (Task 4).

---

### Task 1 (A): Candidate laws and screening

**Files:** Modify `src/physlaw/tasks.py`. Create `src/physlaw/screen.py`. Test `tests/test_tasks.py`, `tests/test_screen.py`.

**Produces:** `CANDIDATES: dict[str, tuple[Law, ...]]` in the order above; `USED: frozenset[str]` for the † laws; `keep(recognized, ceiling, round_one, equal, favored) -> bool`; `assign(kept: dict[str, list[str]]) -> tuple[dict, dict]` (development, test); command `python -m physlaw.screen --seeds ... --jobs N`.

- [x] Failing tests: every formula equals a NumPy version written in the test; each law is `in_family` for its own family and for no other except polynomial; `keep` at each limit and one past it; `assign` never puts a used law in the test set, and raises when a family has fewer than four.
- [x] Implement, run the whole suite, commit `add candidate laws and screening`.
- [x] Run the screening, record every candidate and its numbers here, then add `BALANCED_DEV` and `BALANCED_TEST` to `tasks.py` and commit.

### Task 2 (A): Balance gate

**Files:** Create `src/physlaw/balance.py`. Test `tests/test_balance.py`.

**Produces:** `best_constant(results) -> str`; `balance_passes(against_uniform, against_constant) -> bool`; command `python -m physlaw.balance --seeds ... --budget ... --jobs N --log FILE`, which prints recovery for every law and favored family.

- [x] Failing tests: the oracle is the matching family for each law; `best_constant` on a hand-written table; both intervals must be above zero; a bound of about 1e-18 fails.
- [x] Implement, run the whole suite, commit, get one fresh review, then run gate A once and record it.
- [x] **Stop. Report to the user.**

### Task 3 (B): Shared advice input and rule advice

**Files:** Create `src/physlaw/advice.py`. Test `tests/test_advice.py`.

**Produces:** `Evidence` (frozen, JSON-ready); `gather(train: Split, populations) -> Evidence`; `rule_advice(e: Evidence) -> np.ndarray`.

- [x] Failing tests: scaling the residuals of one family by 1,000 gives identical evidence; no field name or value holds fitness, a formula or an evaluation count; changing validation, holdout or test data changes nothing; a population without a formula and all-zero residuals give valid JSON without NaN; rule advice on hand-written correlations; all zeros when the range is below 0.1.
- [x] Implement, run the whole suite, commit `add advice input and frozen rule`.

### Task 4 (B): Arms

**Files:** Modify `src/physlaw/portfolio.py`. Create `src/physlaw/phase4.py`. Test `tests/test_portfolio.py`, `tests/test_phase4.py`.

**Produces:** `Portfolio(..., advise: Callable[[Evidence], np.ndarray] | None = None, advise_at: tuple[int, ...] = (2, 5))`; `RoundLog.advice`; `verdict(interval, delta) -> str` with the four rows of the design; commands `tune` and `final`.

- [x] Failing tests: a pinned hash for the portfolio without advice; all own-operator arms are identical through round 1; advice is asked for exactly twice and kept in between; Shuffled uses one permutation per run; Combined with zero advice equals Softmax run for run; `verdict` for every row, including a win inside ±δ; the command refuses test laws without `--final`.
- [x] Implement, run the whole suite, commit. Tune Softmax and Rule, record and commit the settings.

### Task 5 (C): LLM client and pilot

**Files:** Create `src/physlaw/llm.py`. Modify `pyproject.toml` (optional group `llm`), `src/physlaw/phase4.py` (command `pilot`). Test `tests/test_llm.py`.

**Produces:** `Advisor(config: LLMConfig, record: Path, cap_usd: float, client=None)`, callable as `advise`; `CapReached`; `accuracy(advice, correct) -> float`.

- [x] Before writing it, read the current documentation for structured output, stop reasons and prices.
- [x] Failing tests with a fake client: a valid answer; each kind of bad output, then one retry, then zeros and a count; a connection error stops the run; an identical request is not sent twice; a resumed run sends only what is missing; two processes writing the record do not damage it; the cap stops before the next call; no credential appears in the record.
- [x] Implement, run the whole suite, commit, get one fresh review of stages B and C.
- [ ] **Stop. Ask the user to approve the pilot spending and to sign in.** Then run the pilot once and record it.
- [ ] **Stop. Report accuracy and measured cost to the user.**

### Task 6 (D): Final test

- [ ] After approval: tune LLM only and Combined, commit every setting.
- [ ] Run the final test once, recalculate it separately from the log, and record it pass, fail or inconclusive.

## Left out on purpose

- The structural editor and the comparison with PySR and LLM-SR: phase 5.
- Trying several models or prompts: each one is another chance to win by luck.
- Showing the LLM formulas: it could then recognize the law, which is a different question.
