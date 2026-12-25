# Phase 3: Parallel Populations, Uniform and Softmax Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

Status: **approved and built.**

**Goal:** Run five hypothesis populations on one shared budget, and find out whether giving the budget to the right one matters.

**Architecture:** `Population` becomes resumable. `families.py` builds trees around each hypothesis. `allocator.py` turns scores into weights. `portfolio.py` runs the rounds and logs them. `phase3.py` compares Uniform, Softmax and Oracle.

**Tech Stack:** Python, NumPy, SciPy, SymPy, pytest, uv (nothing new)

**Spec:** `docs/physlaw-sr-design.md`, sections 2 and 3 (layer 4, hypothesis drift), phase 3 row

## What the trials showed

With fixed weights the populations do not affect each other, so Uniform and Oracle could be simulated on throwaway code before any allocator exists. Oracle gives 84% of the budget to the correct family and 4% to each other one.

**At 300,000 evaluations there is no clear room for allocation.** Clean data, six hard laws, 6 seeds:

| Population size | Uniform | Oracle |
|---|---|---|
| 100 | 30 of 36 | 30 of 36 |
| 300 | 31 of 36 | 34 of 36 |

**At smaller budgets there is some.** Population 100, 10 new seeds, four laws (see below), clean and 1% noise together:

| Budget | Oracle − Uniform, recovery | 95% interval |
|---|---|---|
| 50,000 | +0.15 | +0.03 to +0.29 |
| 100,000 | +0.18 | +0.06 to +0.30 |

These numbers chose the settings, so they are not the gate result. They are probably a little optimistic. The gate uses new seeds.

## Decisions to approve

1. **Budget 100,000 evaluations per run, population size 100.** Filling a population of 600 costs about 30,000 evaluations, so five of them could not even start.
2. **The gate pools four laws:** power + log, Gaussian, two exponentials, exponential + linear.
   - *Hill* is run and reported but not pooled. It belongs to none of the five families, and the design reports such laws separately. With it, the trial difference at 100,000 falls to about +0.12 in each noise setting. I separated it after seeing that.
   - *Logistic* is left out. The logistic family finds it while filling, so it cannot test allocation.
3. **Families differ by their starting trees and re-injected trees,** not by their operators. All populations keep all operators, because operator weights showed no gain in phase 2.
4. **`ε = 0.2`** for Softmax and Oracle, so Oracle is the strongest allocation this rule allows.

## Known limit

Three of the four pooled laws favor the exponential family. This is acceptable here: the gate asks only whether *any* room exists. **It is not acceptable in phase 4,** where an LLM that always answers "exponential" would look clever. Phase 4 needs a development set balanced across families before any LLM run.

## Global Constraints

- One input variable. No LLM, advice, rule advice or migration in this phase.
- One shared `Counter` per run. Constant fitting counts. The total never exceeds the budget.
- All arms use the same data, and the same random stream per family, for a given law and seed.
- The allocator sees validation fitness only. Test data is used for reporting only.
- `Population.run()` must behave exactly as it does now.
- Operator weights and constraints stay off.
- All randomness comes from a passed `numpy.random.Generator`.
- Stage files by name. Never `git add -A`.
- Seeds 2000–2005 and 2010–2019 were used in the trials. Do not use them for tuning or the gate.

## Review Focus

1. A population with no valid formula, or all of them empty: weights stay finite and sum to 1 (Task 3).
2. All scores equal or almost equal: weights stay close to uniform (Task 3).
3. A grant smaller than one candidate costs: the debt carries over, nothing is lost or repeated (Task 1).
4. The budget runs out while a population is filling or in the middle of a round: the run ends normally and still returns the best formula (Task 4).
5. Splitting a budget into rounds must not change what one population does (Task 1).

---

### Task 1: Resumable population

**Files:** Modify `src/physlaw/population.py`. Test `tests/test_population.py`.

**Interfaces:**
- Consumes: `Counter`, `BudgetExhausted`, `lambda_at(t, cfg)`.
- Produces:
  - `Population.advance(grant: int) -> None`: adds `grant` to an allowance, then handles whole candidates while the allowance is above 0. An overspend is carried as debt to the next call. `BudgetExhausted` is passed on to the caller.
  - `Population.progress: float | None = None`: when set, it replaces `counter.fraction` in the penalty schedule.
  - `Population.spent: int`: evaluations used by this population.
  - `Population._new_candidate() -> Node`: the hook that `_sized_tree` calls to make a random tree.

- [ ] **Step 1: Pin current behavior.** `test_run_is_unchanged`: for laws `logistic` and `hill`, seed 0, budget 5,000, compare `[(t, to_text(i.expr)) for t, i in history]` and the final `counter.spent` with values recorded from the current code. This test passes before and after the change.
- [ ] **Step 2: Write the failing tests**
  - `test_rounds_do_not_change_the_search`: with `progress = 0.5` fixed, one `advance(6000)` and sixty `advance(100)` calls give the same history and the same individuals.
  - `test_overspend_is_paid_back`: after 50 calls of `advance(10)`, `0 <= spent - 500 <= 210`.
  - `test_progress_sets_the_penalty`: `_fitness` of one individual with `progress = 1.0` equals `penalized(base, size, lambda_at(1.0, cfg), cfg)`.
- [ ] **Step 3: Run** `uv run --no-sync pytest -q tests/test_population.py`. Expected: the three new tests FAIL on `advance` or `progress`; the pinned test passes.
- [ ] **Step 4: Implement.** Move the seed and fill loops into one `_next()` that handles exactly one candidate and keeps its position and failure count on the instance. `run()` calls `_next()` until `BudgetExhausted`.
- [ ] **Step 5: Run the whole suite.** Expected: all pass.
- [ ] **Step 6: Commit** `make populations resumable`

### Task 2: Hypothesis families

**Files:** Create `src/physlaw/families.py`. Test `tests/test_families.py`.

**Interfaces:**
- Consumes: `random_tree`, `_replace`, `_subtrees`, `Population._new_candidate`.
- Produces:
  - `FAMILIES = ("exponential", "power", "logarithmic", "polynomial", "logistic")`
  - `core(family: str, rng) -> Node`, constants uniform in [−3, 3]:

    | Family | Core |
    |---|---|
    | exponential | `exp(c·x)` |
    | power | `x ** c` |
    | logarithmic | `log(x)` |
    | polynomial | `x·x` |
    | logistic | `c / (c + exp(c·x))` |
  - `family_tree(family, rng, operators, max_size) -> Node`: a random tree with one random leaf replaced by the core.
  - `in_family(family: str, e: Node) -> bool`, used for the drift log only:

    | Family | True when the tree has |
    |---|---|
    | exponential | `exp` of something with `x`, or a constant raised to something with `x` |
    | power | something with `x` raised to a constant |
    | logarithmic | `log` of something with `x` |
    | polynomial | a product with `x` on both sides |
    | logistic | a division whose denominator is a sum or difference containing an exponential |
  - `FamilyPopulation(Population)`: takes `family`, and has `reinject(count: int) -> None`. Each new tree is scored, then replaces the loser of a tournament even when its fitness is lower. Invalid trees and repeated skeletons are skipped.

- [ ] **Step 1: Write the failing tests**
  - `test_every_family_tree_is_in_its_family`: 200 trees per family, all `in_family`, all within `max_size`.
  - `test_plain_line_is_in_no_family`: `2·x + 1` is false for all five.
  - `test_reinjection_adds_the_family_back`: replace all individuals of an exponential population with valid trees outside the family, call `reinject(5)`, and at least one individual is `in_family`. Population size is unchanged and skeletons stay unique.
  - `test_reinjection_costs_evaluations`: `counter.spent` rises.
  - `test_unknown_family_is_rejected`: `ValueError`.
- [ ] **Step 2: Run** `uv run --no-sync pytest -q tests/test_families.py`. Expected: FAIL, module missing.
- [ ] **Step 3: Implement**
- [ ] **Step 4: Run the whole suite.** Expected: all pass.
- [ ] **Step 5: Commit** `add hypothesis families`

### Task 3: Budget weights

**Files:** Create `src/physlaw/allocator.py`. Test `tests/test_allocator.py`.

**Interfaces:**
- Produces:
  - `MIN_STD = 0.01`
  - `z_scores(fitness: Sequence[float | None]) -> np.ndarray`: `None` takes the lowest of the others; all `None` gives zeros; the divisor is `max(std, MIN_STD)`.
  - `weights(scores: np.ndarray, epsilon: float, tau: float, beta: float = 0.0, advice: np.ndarray | None = None) -> np.ndarray`: the design's rule. `advice` exists so phase 4 needs no new formula.
  - `favor(index: int, k: int, epsilon: float) -> np.ndarray`: the Oracle's weights.
  - `split(total: int, w: np.ndarray) -> list[int]`: whole evaluations that sum exactly to `total`, using largest remainders.

- [ ] **Step 1: Write the failing tests**
  - `test_weights_match_the_design_rule`: scores `[2, 0, 0, 0, -2]`, `ε = 0.2`, `τ = 1` against values from the formula written out in the test.
  - `test_equal_scores_give_uniform_weights`.
  - `test_tiny_differences_are_not_inflated`: fitness `[0.9, 0.9001, 0.9, 0.9, 0.9]`, `τ = 1`: every weight within 0.01 of 0.2.
  - `test_empty_population_gets_the_lowest_score` and `test_all_empty_gives_uniform`.
  - `test_floor_holds`: with `τ = 0.01`, no weight is below `ε/k`, and all are finite.
  - `test_favor`: `favor(0, 5, 0.2)` is `[0.84, 0.04, 0.04, 0.04, 0.04]`.
  - `test_split_loses_nothing`: 100 random weight vectors, `sum(split(9_999, w)) == 9_999`.
  - `test_advice_overturns_a_clear_leader_only_above_the_threshold`: scores of one clear leader with k = 5; full opposing advice on the leader and full support for one rival flips the order at `β·τ = 1.3` and not at `1.2`.
- [ ] **Step 2: Run** `uv run --no-sync pytest -q tests/test_allocator.py`. Expected: FAIL, module missing.
- [ ] **Step 3: Implement**
- [ ] **Step 4: Run the whole suite.** Expected: all pass.
- [ ] **Step 5: Commit** `add budget weights`

### Task 4: Portfolio

**Files:** Create `src/physlaw/portfolio.py`. Test `tests/test_portfolio.py`.

**Interfaces:**
- Consumes: Tasks 1 to 3.
- Produces:
  - `Allocate = Callable[[list[float | None]], np.ndarray]`: best validation fitness per family in, weights out.
  - `RoundLog(round, weights, fitness, spent, in_family)`: one entry per round; the last four are lists in `FAMILIES` order.
  - `Portfolio(data: Data, budget: int, seed: int, allocate: Allocate, rounds: int = 10, population_size: int = 100, reinject: int = 3)` with `.run()`, `.best: Individual | None`, `.history`, `.log: list[RoundLog]`, `.counter`.

Rules for one round:
1. Ask `allocate` for weights, using fitness from the end of the last round.
2. Set every population's `progress` to the fraction of the total budget spent at the start of the round.
3. `split` the round's budget, and `advance` each population by its share. Re-inject first, except in round 1. Re-injection is paid from the share.
4. The order starts at family `round % 5`, so the order changes between rounds. (With 10 rounds the last one always ends at logistic; see the gate result.)

Family `i` uses `default_rng([seed, 1, i])` in every arm. `.history` holds only improvements of the overall best, with shared-counter times.

- [ ] **Step 1: Write the failing tests**
  - `test_budget_is_respected`: `counter.spent <= budget` and `>= budget - 210`, for Uniform and for weights that favor one family.
  - `test_arms_start_from_the_same_trees`: the first 10 individuals of each family are equal under two different allocators.
  - `test_favored_family_gets_its_share`: with `favor(0, 5, 0.2)`, family 0 spends 82% to 86% of 50,000.
  - `test_runs_are_repeatable`: same seed gives the same history and log.
  - `test_small_budget_ends_normally`: budget 300 returns a best formula or `None` and does not raise.
  - `test_log_records_every_round`: 10 entries, weights sum to 1, `in_family` holds one boolean per family.
  - `test_history_only_improves`: `val_fitness` and times both increase.
- [ ] **Step 2: Run** `uv run --no-sync pytest -q tests/test_portfolio.py`. Expected: FAIL, module missing.
- [ ] **Step 3: Implement**
- [ ] **Step 4: Run the whole suite.** Expected: all pass.
- [ ] **Step 5: Commit** `run hypothesis populations on a shared budget`

### Task 5: Phase 3 command

**Files:** Create `src/physlaw/phase3.py`. Modify `src/physlaw/gate.py` to move the judging half of `search_and_judge` into `judge(law, seed, best, history, data) -> RunResult`, used by both. Test `tests/test_phase3.py`.

**Interfaces:**
- Consumes: `Portfolio`, `weights`, `favor`, `judge`, `paired_interval` from `phase2.py`.
- Produces:
  - `ARMS = ("uniform", "softmax", "oracle")`, `EPSILON = 0.2`
  - `POOLED = {"power_log": "logarithmic", "gaussian": "exponential", "two_exponentials": "exponential", "exponential_linear": "exponential"}`. The value is the family Oracle favors.
  - `REPORTED = {"hill": "logistic"}`. No family is correct for Hill; logistic is the closest in shape.
  - `run_arm(arm, law, seed, noise, budget, tau) -> tuple[RunResult, list[RoundLog]]`
  - Command: `python -m physlaw.phase3 --seeds ... --budget 100000 --tau T --jobs N [--arms ...] [--log FILE]`. `--log` writes one JSON line per run with every round.
  - The gate line, using `paired_interval(..., level=0.95)` on recovery differences averaged over both noise levels per law and seed. Exit code 0 for PASS, 1 for FAIL.

Printed report: recovered runs per arm, law and noise; Oracle − Uniform (the gate); Softmax − Uniform (a result, not a gate); how often the final formula has left the family of its population; and the mean share each family received.

- [ ] **Step 1: Write the failing tests**
  - `test_gate_needs_the_whole_interval_above_zero`: `(0.1, 0.01, 0.2)` passes; `(0.1, 0.0, 0.2)` and `(0.1, -0.01, 0.2)` fail.
  - `test_hill_is_reported_but_not_pooled`: results where only Hill differs give a pooled difference of 0.
  - `test_noise_levels_are_averaged_per_seed`: a hand-written example with a known mean.
  - `test_command_runs_every_arm`: seeds 1, budget 600, 2 jobs: 3 arms × 5 laws × 2 noise levels = 30 run lines, and 30 JSON lines.
  - `test_gate_requires_both_compared_arms`: `--arms softmax` alone skips the gate line and exits 0, so tuning can use the same command.
- [ ] **Step 2: Run** `uv run --no-sync pytest -q tests/test_phase3.py`. Expected: FAIL, module missing.
- [ ] **Step 3: Implement**
- [ ] **Step 4: Run the whole suite.** Expected: all pass.
- [ ] **Step 5: Commit** `add phase 3 comparison`

## Tuning Softmax, before the gate

- Try `τ` in {0.25, 0.5, 1, 2}, Softmax arm only, on seeds 3000–3009.
- Keep the `τ` with the highest pooled recovery. On a tie, keep the larger one, which is closer to Uniform.
- Write it into this document before the gate runs. Phase 4 tunes all arms again with equal effort, as the design requires.

**Result: `τ = 0.5`, fixed before the gate ran.** Pooled recovery of 80 runs each:

| `τ` | 0.25 | 0.5 | 1 | 2 |
|---|---|---|---|---|
| Recovered | 36 | 36 | 33 | 24 |

0.25 and 0.5 tie, so the larger one is kept.

## Gate

| Setting | Value |
|---|---|
| Arms | Uniform, Softmax, Oracle |
| Laws | Four pooled, plus Hill reported |
| Noise | 0 and 1% |
| Budget | 100,000 evaluations |
| Seeds | 4000 to 4023 (24, never used before) |
| Total | 720 runs |

**PASS** when the 95% interval of Oracle − Uniform recovery, pooled over the four laws, is entirely above 0.

From the trial spread, 24 seeds give about an 80% chance to confirm a true difference of 0.12, and more for 0.15.

No seeds are added after the results are seen, and the rule does not change.

| Result | Next |
|---|---|
| PASS | Plan phase 4, starting with a balanced development set |
| FAIL | Do not start phase 4 on these tasks, because an LLM could not show a gain either. Report it and choose with you: harder tasks, families that differ more, or stop here with a negative result |

Softmax against Uniform is reported either way.

Long runs use a memory-backed copy of the code and write there first, because the external drive has disconnected during a run.

## Gate result: FAIL

720 runs, code at commit `bd63cba`, `τ = 0.5`, exactly as planned. Full output: [results/phase-3-gate.txt](../results/phase-3-gate.txt), with every round in [phase-3-gate.jsonl](../results/phase-3-gate.jsonl).

| Pooled recovery against Uniform (0.375) | Difference | 95% interval |
|---|---|---|
| **Oracle (the gate)** | +0.052 | −0.031 to +0.135 |
| Softmax (reported) | +0.036 | −0.047 to +0.115 |

Recovered runs of 24, Uniform / Softmax / Oracle:

| Law | Clean | 1% noise |
|---|---|---|
| Power + log | 17 / 10 / 14 | 1 / 1 / 2 |
| Gaussian | 15 / 14 / 12 | 6 / 7 / 3 |
| Two exponentials | 7 / 12 / 11 | 0 / 1 / 3 |
| Exponential + linear | 22 / 22 / 21 | 4 / 12 / 16 |
| Hill (not pooled) | 11 / 11 / 15 | 5 / 5 / 6 |

- **The trial gain of +0.18 did not hold up.** It was measured on the runs that chose the settings.
- **The favored family is not always the useful one.** Oracle did no better than Uniform on power + log and Gaussian, and better on two exponentials and exponential + linear.
- **Seen after the run, so only a hint:** at 1% noise Oracle − Uniform is +0.135 (+0.031 to +0.240); on clean data it is −0.031 (−0.146 to +0.083). Most of the noisy gain comes from one law, exponential + linear.
- **Softmax gives logistic the largest share (34% on the pooled laws),** although it is the correct family of none of them.
- **Why the oracle gains so little:** on clean data the correct family led only about 18 of Uniform's 61 recoveries. The other families can reach the same laws, and Oracle takes their budget away.
- **Floor populations hardly evolve.** With 4% of the budget they get about 4,000 evaluations. In 6 repeated Oracle runs only 2 of 24 had finished filling. The design says they still evolve; at these settings that is mostly false.

A fresh review found no bug behind the failure. It repeated 12 gate runs exactly. It also found that logistic, last in the final round of every run, loses up to 0.6% of the budget. This is the same in all arms and too small to matter. The share figures in the saved text output include Hill; the ones above do not.

**As fixed in advance:** phase 4 does not start on these tasks. (A later, separately approved test with [own operators per family](phase-3-own-operators-test.md#result-pass) passed.)

## Left out on purpose

- LLM advice, rule advice, and the Shuffled, LLM-only and Combined arms: phase 4.
- Migration between populations: excluded by the design.
- Tuning `ε`, the number of rounds, or the re-injection count: fixed here, so that only `τ` is tuned.
