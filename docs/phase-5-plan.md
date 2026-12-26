# Phase 5: Structural Editor and Baselines

Status: **being built. No benchmark has run.** The user runs the measurements later. Spec: [design](physlaw-sr-design.md), sections 3 and 5.

**Order matters.** The phase 4 [final test](phase-4-final-test.md) should run before any phase 5 comparison uses the test laws. The editor is off in every phase 4 arm.

## Part 1: the rest of phase 4

The three LLM arms (`llm_only`, `combined`, `shuffled`) can now run with the free local model, through `tune` and `final` in `phase4.py`. Nothing about the approved four-arm test changes: same default arms, settings, seeds and report.

- An outage of the local server stops the command. It never becomes a failed run or zero advice. Answers are kept, so a second start asks only what is missing.
- `final` still refuses an arm without a tuned setting, so the LLM arms need `tune` first.
- With `combined`, the report adds the main claim of the design: Combined must beat Softmax, Shuffled **and** Rule.
- The pilot was skipped, so nothing shows yet that this model gives a useful signal. Run the pilot first.

## Part 2: structural editor

At the start of rounds 3 and 6, the editor may change the best formula of each population once.

| Edit | What it does | Nodes added |
|---|---|---|
| `replace` | Another operator with the same number of inputs | 1 |
| `wrap` | Puts a node into one of: `exp(N)`, `log(N)`, `N + C`, `N * C`, `N ** C`, `C / N`, `N + x`, `N * x`, `N / x` | 1 or 2 |
| `delete` | Removes a node; the other input of its parent takes the place | 0 |
| `insert` | `N + P` or `N * P`, with P one of `x * x`, `C * x`, `x ** C`, `log(x)`, `exp(x)` | 3 or 4 |

- **Code applies the edit, fitness judges it.** An edited formula is scored like any child and enters the population only if it beats a weak member. Its evaluations come out of that population's share.
- **Cap: 4 added nodes,** per edit and per lineage. The smallest law has 5. Children inherit the count, and a crossover adds both parents' counts. A replaced operator counts too.
- **The model sees** the same residual shapes and data shape as the advisor, plus each formula as a numbered skeleton with constants shown as `C`. It sees no fitness, no error size and no constants.
- **A bad answer** gets one retry, then no edits. An edit that does not fit the formula is skipped and counted.

**Three settings:** `off`, `random` (a random valid edit from the same menu) and `llm`. The random one is the control: without it, a gain could come from extra mutation instead of from the model.

`python -m physlaw.phase5 edit --editors off random llm --seeds ... --log FILE`

Verdicts: `llm − off` and `llm − random`. For information: `random − off`.

## Part 3: baselines

`python -m physlaw.phase5 compare --methods physlaw pysr pysr_time llmsr --seeds ... --log FILE`

| Method | Limit |
|---|---|
| `physlaw` | Evaluations. No editor, no constraints |
| `pysr` | The same number of evaluations (`max_evals`) |
| `pysr_time` | The same wall time as `physlaw` had on that law, seed and noise level |
| `llmsr` | The same number of evaluations, and a limit on questions |

The same rules for all: data, operators (`+ − * / ^ exp log`), at most 30 nodes, constants fitted on the train split only, the final formula chosen by validation fitness with the fixed size penalty, and the same recovery check.

**PySR** is optional (`uv sync --group baselines`) and downloads Julia on first use. It runs on one core with a fixed seed. Exponents are limited to a single node, as its documentation advises, which helps it here.

**LLM-SR is our own small version, not the official program.** Taken from the official code: 10 islands, 2 earlier formulas per question, sorted from worse to better, 4 answers per question, scores drawn with temperature 0.1, shorter formulas preferred. Different:

- The answer is parsed into a formula and **never executed**.
- The score is the error divided by the variance of `y`, so that the temperature means the same for every law.
- Constants are fitted by our least squares, not BFGS, and every number in a formula is fitted.
- No reset of weak islands. The official one happens every four hours.
- The local model is much smaller than those in the paper. A loss of `llmsr` says little about LLM-SR itself.

## Measuring, later

Nothing here is approved as a benchmark yet. Before the first one, fix seeds, laws and settings in this file. Free seeds: 6300 to 6307 (pilot), 6400 and up for tuning, 7100 and up for phase 5.

On this computer one question takes about a minute without thinking. That gives about 2 minutes per run with the LLM editor, and more than an hour and a half per run for `llmsr` with 100 questions.
