# Phase 5: Structural Editor and Baselines

Status: **built, no benchmark has run.** The user runs the measurements later. Spec: [design](physlaw-sr-design.md), sections 3 and 5.

**Order matters.** The phase 4 [final test](phase-4-final-test.md) should run before any phase 5 comparison uses the test laws. The editor is off in every phase 4 arm.

## Part 1: the rest of phase 4

The three LLM arms (`llm_only`, `combined`, `shuffled`) can now run with the free local model, through `tune` and `final` in `phase4.py`. Nothing about the approved four-arm test changes: same default arms, settings, seeds and report.

- An outage of the local server stops the command. It never becomes a failed run or zero advice. Answers are kept, so a second start asks only what is missing.
- `final` still refuses an arm without a tuned setting, so the LLM arms need `tune` first.
- With `combined`, `softmax`, `shuffled` and `rule` together, the report adds the main claim of the design: Combined must beat the other three. If one is missing, the report says so and shows the intervals for information only.
- The [pilot](phase-4-local-pilot.md#result-fail) ran and **failed**: this model names the right hypothesis no more often than chance. So the three LLM arms are not tuned and do not run with it.

## Part 2: structural editor

At the start of rounds 3 and 6, the editor may change the best formula of each population once.

| Edit | What it does | Nodes added |
|---|---|---|
| `replace` | Another operator with the same number of inputs | 1 |
| `wrap` | Puts a node into one of: `exp(N)`, `log(N)`, `N + C`, `N * C`, `N ** C`, `C / N`, `N + x`, `N * x`, `N / x` | 1 or 2 |
| `delete` | Removes a node; the other input of its parent takes the place | 0 |
| `insert` | `N + P` or `N * P`, with P one of `x * x`, `C * x`, `x ** C`, `log(x)`, `exp(x)` | 3 or 4 |

- **Code applies the edit, fitness judges it.** An edited formula is scored like any child and enters the population only if it beats a weak member. Its evaluations come out of that population's share.
- **Cap: 4 added nodes,** per edit and per lineage. The smallest law has 5. A child inherits the edits of all its ancestors, from both parents, and a child whose edits add up to more than 4 is not bred. A replaced operator counts too. Evolution may still copy an inserted piece, as it copies any other: the cap limits what the editor adds, not what evolution does with it.
- **The model sees** the same residual shapes and data shape as the advisor, plus each formula as a numbered skeleton with constants shown as `C`. It sees no fitness, no error size and no constants.
- **A bad answer** gets one retry, then no edits. An edit that does not fit the formula is skipped and counted.

**Three settings:** `off`, `random` (a random valid edit from the same menu) and `llm`. The random one is the control: without it, a gain could come from extra mutation instead of from the model.

`python -m physlaw.phase5 edit --editors off random llm --seeds ... --log FILE`

Verdicts: `llm − off` and `llm − random`. For information: `random − off`.

## Part 3: baselines

`python -m physlaw.phase5 compare --methods physlaw pysr pysr_time llmsr physlaw_few --seeds ... --log FILE`

| Method | Limit |
|---|---|
| `physlaw` | Evaluations. The Softmax arm: no model, no editor, no constraints |
| `pysr` | The same number of evaluations (`max_evals`, counted by PySR) |
| `pysr_time` | The same wall time as `physlaw` had on that law, seed and noise level |
| `llmsr` | At most the same number of evaluations, and at most `--answers` model answers |
| `physlaw_few` | The number of evaluations that `llmsr` used |

LLM-SR stops at whichever limit comes first. With 100 answers it used about 75,000 evaluations in a check with a stand-in model. `physlaw_few` makes that comparison fair in every case, so the verdict uses `physlaw_few − llmsr`, and `physlaw − llmsr` is for information. The other verdicts are `physlaw − pysr` and `physlaw − pysr_time`.

The same rules for all: data, operators (`+ − * / ^ exp log`), at most 30 nodes, the final formula chosen by validation fitness with the fixed size penalty, and the same recovery check. The baselines search on the train and holdout splits together, because PhysLaw-SR uses both too. Where a choice was open, it favors the baseline.

**PySR** is optional (`uv sync --group baselines`) and downloads Julia on first use. It runs on one core with a fixed seed. Compiling is not counted. Exponents are limited to a single node, as its documentation advises. Its best formulas get one more constant fit. **"Equal evaluations" is approximate here:** PySR checks its limit only from time to time, and it may count constant fitting differently. Small budgets can favor it a lot. On the first real run, compare its own count with the limit. **The adapter is tested with a stand-in only, because PySR is not installed.**

**LLM-SR is our own small version, not the official program.** Taken from the official code: 10 islands, 2 earlier formulas per prompt, sorted from worse to better, 4 answers per prompt, scores drawn with temperature 0.1, shorter formulas preferred. Different:

- The answer is parsed into a formula and **never executed**.
- The score is the error divided by the variance of `y`, so that the temperature means the same for every law.
- Every constant is fitted by our least squares from 5 starting points, not by BFGS from one. From `C = 1` alone, even the right formula often fails.
- The prompt has no description of the problem, only `y = f(x)`.
- No reset of weak islands. The official one happens every four hours.
- The local model is much smaller than those in the paper. A loss of `llmsr` says little about LLM-SR itself.

**No LLM arm of PhysLaw-SR is in `compare`.** Only an arm that won its test may stand for the project, and none of them has run. If Combined wins, add it here, with its tokens.

## Review

One fresh review: no critical finding, 2 important, 6 minor. All are fixed or stated above. The important ones: a cut-off log could still give a verdict, and one dead process ended the whole command.

## Measuring, later

In this order:

1. **[Final test](phase-4-final-test.md) of phase 4**, without an LLM. **Done:** following the scores helps very little, the rule adds nothing.
2. **[Pilot](phase-4-local-pilot.md)**: does the local model name the right hypothesis more often than chance? **Done: no.** The LLM arms stop here.
3. **Dropped, because the pilot failed.** Tune `llm_only` and `combined` (`python -m physlaw.phase4 tune`), then `final` with all seven arms on seeds that no arm has used.
4. **Editor** on development laws, then once on the test laws.
5. **Comparison** with PySR and LLM-SR. PySR must be installed first.

After step 1 the test laws are no longer unseen. Every later step must choose its settings on development laws only, and its report must say which use of the test laws it is.

Nothing here is approved as a benchmark yet. Before the first one, fix seeds, laws, `--answers` and `--jobs` in this file. Free seeds: 6400 and up for tuning, 7100 to 7199 for phase 5. Without `--final`, only development laws run.

Time with the local model on this computer, without thinking: about 100 s per editor question, so about 3 minutes per run with two questions, one at a time. A formula answer for `llmsr` takes 1 to 6 s, so 100 answers take 3 to 10 minutes. For `pysr_time`, keep `--jobs` at or below the number of fast cores, so that runs do not slow each other down.

**Memory:** start `llama-server` with `--load-mode none --cache-ram 0`. By default it keeps up to 8 GB of old prompts, which stopped the pilot twice.

**Interruptions:** run the same command again with the same `--log` and `--record`. Finished runs and answers are kept. The log starts with its plan, so it cannot be mixed with another experiment, and `report` refuses it until every run is there. If a process dies, for example inside Julia, only that law, seed and noise level is marked as failed, for all methods in it. (`phase4` needs a new `--log`; only its answers are kept.)
