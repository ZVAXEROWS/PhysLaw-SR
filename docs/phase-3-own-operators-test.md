# Phase 3 last test: families with their own operators

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

Status: **approved, reviewed before the run, run once: PASS.** See [the result](#result-pass). The sections before it are as approved, and no trial search was run to prepare them. The failed gate in the [phase 3 plan](phase-3-plan.md#gate-result-fail) stays on record whatever happens here.

**Question:** if each hypothesis searches mostly with its own operators, does it matter which one gets the budget?

**Spec:** `docs/physlaw-sr-design.md`, section 3, layer 2: "each population always keeps full weight on the operators that define its family".

## Why

In the failed gate, families differed only in their starting trees. On clean data the correct family led only about 18 of Uniform's 61 recoveries, because the others could reach the same laws. This test makes the families differ in how they search too.

## The change

| Family | Full weight (10) | Rare (1) |
|---|---|---|
| Exponential | `+ − × ÷`, `exp` | `log`, `pow` |
| Power | `+ − × ÷`, `pow` | `exp`, `log` |
| Logarithmic | `+ − × ÷`, `log` | `exp`, `pow` |
| Polynomial | `+ − × ÷` | `exp`, `log`, `pow` |
| Logistic | `+ − × ÷`, `exp` | `log`, `pow` |

- No operator is removed, so every law stays reachable by every family.
- 10 to 1 is the ratio from phase 2. It was not tuned for this test.
- The weights depend only on the family, never on the data or the law.
- Everything else stays as in the failed gate: starting trees, re-injection, population 100, 10 rounds, `ε = 0.2`.

**Two limits of this change**
- Exponential and logistic get the same operators. They still differ only in their trees.
- Changing `exp` to another one-input operator in a mutation always gives `log`, and the reverse, because there are only two. Weights cannot make that rarer.

## The safeguard

Restricting families could make Uniform worse. Oracle would then win only because its opponent got weaker. So Oracle must beat **both**:

| Comparison | What it rules out |
|---|---|
| New Oracle − **today's** Uniform | A win created by weakening the baseline |
| New Oracle − new Uniform | A win that comes from better families, not from allocation |

## The test

| Setting | Value |
|---|---|
| Arms | `uniform` (today's families), `uniform_own`, `oracle_own` |
| Pooled laws | Power + log, Gaussian, two exponentials, exponential + linear |
| Reported only | Hill |
| Noise | 0 and 1%, averaged per law and seed |
| Budget | 100,000 evaluations per run |
| Seeds | 5000 to 5039 (40, never used before) |
| Total | 1,200 runs, about 35 minutes on 8 jobs |

**PASS** when both 95% intervals of the recovery difference are entirely above 0. They use the same pooling, pairing and bootstrap as the failed gate. Requiring both makes the rule stricter, so no correction for two comparisons is needed.

**Why 40 seeds:** calculated from the spread in the saved gate log.

| True gain | Chance to confirm one comparison | Chance to confirm both, at least |
|---|---|---|
| 0.15 | 99% | 98% |
| 0.12 | 95% | 90% |
| 0.10 | 85% | 70% |
| 0.08 | 67% | 34% |

A gain below about 0.10 may be missed. An LLM would capture only part of the oracle's gain, so a smaller one would be very hard to detect in phase 4 anyway.

Softmax is left out. It would need new tuning, and the question here is only whether there is room.

## Decided in advance

| Beats today's Uniform | Beats new Uniform | Verdict | Next |
|---|---|---|---|
| Yes | Yes | **PASS** | Plan phase 4 with these families, starting with a development set balanced across families |
| Yes | No | FAIL | The change may help the search, but allocation is not shown to matter. Phase 4 does not start |
| No | Yes | FAIL | The room comes from a weaker baseline. Phase 4 does not start |
| No | No | FAIL | Phase 4 does not start |

On any FAIL, the recommendation is to stop and write up the negative result: *on these tasks, choosing between hypotheses showed no clear benefit over an equal split.* Own operators then stay off by default.

This is the last allocation test on these laws. No seeds are added, the rule does not change, and there is no third version.

## What it cannot show

- Three of the four pooled laws favor the exponential family. A PASS shows that room exists, not that an allocator is clever. That is why phase 4 would start with a balanced set.
- Floor populations get about 4,000 evaluations and mostly do not finish filling. This is unchanged, so that only one thing differs from the failed gate.

## Constraints

- With own operators off, `Portfolio` and the `phase3` command must behave exactly as they do now.
- All arms use the same data and the same random seed per family. `uniform_own` and `oracle_own` start from the same trees.
- Stage files by name. Never `git add -A`.

## Result: PASS

1,200 runs, code at commit `8452a41`, exactly as approved. Full output: [results/phase-3-own-operators.txt](../results/phase-3-own-operators.txt), with every round in [phase-3-own-operators.jsonl](../results/phase-3-own-operators.jsonl). A separate recalculation from the log gives the same numbers.

| Pooled recovery | Difference | 95% interval |
|---|---|---|
| **New Oracle − today's Uniform** | +0.125 | +0.056 to +0.194 |
| **New Oracle − new Uniform** | +0.200 | +0.141 to +0.259 |
| New Uniform − today's Uniform (for information) | −0.075 | −0.138 to −0.009 |

Pooled recovery: today's Uniform 0.353, new Uniform 0.278, new Oracle 0.478.

Recovered runs of 40, today's Uniform / new Uniform / new Oracle:

| Law | Clean | 1% noise |
|---|---|---|
| Power + log | 22 / 17 / 25 | 0 / 3 / 6 |
| Gaussian | 25 / 9 / 17 | 17 / 7 / 10 |
| Two exponentials | 7 / 6 / 23 | 0 / 2 / 5 |
| Exponential + linear | 31 / 35 / 38 | 11 / 10 / 29 |
| Hill (not pooled) | 27 / 33 / 19 | 9 / 8 / 4 |

**What it means:** on these tasks, knowing the right hypothesis is worth about 12 points of recovery over the best equal split tested. An allocator now has something to gain.

**What it does not mean**
- **The safeguard mattered.** Own operators make an equal split worse. Against the new Uniform alone, the gain would have looked like 20 points. The fair number is 12.5.
- **The gain is not general.** It comes mostly from two exponentials and exponential + linear. On the Gaussian the new Oracle is *worse* than today's Uniform: −0.188 (−0.350 to −0.025). On Hill, which has no correct family, favoring logistic also lowers recovery.
- **A wrong choice is costly.** An allocator that is unsure should stay close to an equal split.
- **Three of the four laws favor the exponential family,** so "always exponential" would score well here. This test cannot tell that apart from good judgment.
- **The oracle is an upper reference, not a method.** It is told the answer. Whether a formula or an LLM can get part of the gain is not tested yet.

The per-law figures were read after the run and are not separate tests.

**As fixed in advance:** phase 4 is planned next with these families, starting with a development set balanced across families.

### Task 1: Operators per family

**Files:** Modify `src/physlaw/families.py`, `src/physlaw/portfolio.py`. Test `tests/test_families.py`, `tests/test_portfolio.py`.

**Interfaces:** Produces `family_operators(family: str) -> tuple[str, ...]`, with names repeated by weight as in `SearchSpace.operators`, and `Portfolio(..., own_operators: bool = False)`.

- [ ] **Step 1: Pin current behavior.** `test_default_portfolio_is_unchanged`: power + log, seed 0, budget 10,000, Uniform; compare a hash of the history and log with the value recorded from the current code.
- [ ] **Step 2: Write the failing tests**
  - `test_family_operators`: the counts equal the table above for all five families, and every operator appears at least once.
  - `test_unknown_family_has_no_operators`: `ValueError`.
  - `test_own_operators_reach_each_population`: with `own_operators=True`, each population draws from `family_operators(its family)`.
  - `test_own_operators_make_foreign_ones_rarer`: in 500 logarithmic family trees, `exp` appears less than a third as often as with equal operators.
  - `test_own_operator_arms_start_from_the_same_trees`: Uniform and Oracle weights give the same first 10 individuals per family.
- [ ] **Step 3: Run both test files.** Expected: the new tests FAIL, the pinned one passes.
- [ ] **Step 4: Implement, then run the whole suite.** Expected: all pass.
- [ ] **Step 5: Commit** `give each family its own operators`

### Task 2: Arms and verdict

**Files:** Modify `src/physlaw/phase3.py`. Test `tests/test_phase3.py`.

**Interfaces:**
- Produces arms `uniform_own` and `oracle_own`. The default `--arms` stay `uniform softmax oracle`.
- `pooled_difference(results, arm, seeds, baseline="uniform")`.
- `own_gate_passes(against_today: Interval, against_new: Interval) -> bool`.
- When all three arms of this test are present, the command prints both intervals, `uniform_own − uniform` for information, and PASS or FAIL.

- [ ] **Step 1: Write the failing tests**
  - `test_own_gate_needs_both_intervals_above_zero`: all four rows of the verdict table, and a lower bound of exactly 0 fails.
  - `test_pooled_difference_uses_the_given_baseline`: a hand-written example where the two baselines give different values.
  - `test_own_arms_run`: seed 1, budget 600: 3 arms × 5 laws × 2 noise levels = 30 run lines, both intervals and a verdict.
  - `test_default_command_is_unchanged`: the default arms print no line about own operators.
- [ ] **Step 2: Run** `uv run --no-sync pytest -q tests/test_phase3.py`. Expected: the new tests FAIL.
- [ ] **Step 3: Implement, then run the whole suite.** Expected: all pass.
- [ ] **Step 4: Commit** `add own-operator arms`

### Task 3: Run and record

- [ ] **Step 1:** Get one fresh review of the new code **before** the run, and fix serious findings. A bug found afterwards could not be fixed without a second try.
- [ ] **Step 2:** Repeat three `uniform` runs from `results/phase-3-gate.jsonl` and check that they match exactly.
- [ ] **Step 3:** Run once from the memory-backed copy:
  `python -m physlaw.phase3 --arms uniform uniform_own oracle_own --seeds 5000 ... 5039 --budget 100000 --jobs 8 --log FILE`
- [ ] **Step 4:** Recalculate the result separately from the log, record it here pass or fail, and commit.
