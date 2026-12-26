# Phase 4: Final Test Without an LLM

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

Status: **approved with 70 seeds. The report is built, rehearsed and reviewed. It ran once, and phase 4 is finished: see the [result](#result).** The test laws were screened in stage A, with an equal split and with the right family favored. Softmax and Rule never ran on them.

**Goal:** Find out whether splitting the budget by scores, or by scores plus a fixed rule, recovers more laws than an equal split.

**Architecture:** The arms, their settings and the command exist (`python -m physlaw.phase4 final`). Only the report is extended. Then the test runs once on the ten test laws.

**Tech Stack:** as before. No new package, no LLM, no cost.

**Spec:** [phase-4-plan.md](phase-4-plan.md), stage D. This plan replaces it.

## What this test can and cannot answer

- **It can answer** the open budget question for simple formulas: is following the scores better than sharing equally?
- **It cannot answer** the main question of the project, whether an LLM allocates better than a formula. That stays **untested**: the paid pilot was cancelled for cost. A local pilot ran after this test and [failed](phase-4-local-pilot.md#result-fail), but it covers one small model only.
- **It uses up the test laws.** A later test with an LLM would need new laws that nobody has seen results on.

## The four arms

| Arm | Budget from round 2 on | Setting, fixed in stage B |
|---|---|---|
| `uniform` | Equal, today's families | none |
| `uniform_own` | Equal, own operators | none |
| `softmax` | Follows the validation scores | `ε = 0.4, τ = 0.25` |
| `rule` | Scores plus the frozen rule advice | `ε = 0.4, τ = 0.25, β = 6` |

The last three are identical through round 1. Nothing is tuned again.

## Questions, fixed in advance

| | Comparison | Question |
|---|---|---|
| **Main** | `softmax − uniform_own` | Does following the scores beat an equal split? |
| **Second** | `rule − softmax` | Does advice from the shape of the errors add anything to the scores? |

Only these two get a conclusion. Four more are printed and labelled "for information": `rule − uniform_own`, `softmax − uniform`, `rule − uniform`, `uniform_own − uniform`.

**Verdict** for each, from the difference in recovery, paired by law and seed, averaged over both noise levels, `δ = 0.05`, with a 95% interval that resamples seeds within each law:

| Interval | Verdict |
|---|---|
| Entirely above 0 | Win. If also inside ±0.05: a win too small to matter |
| Entirely below 0 | Loss |
| Contains 0, inside ±0.05 | Equivalent |
| Anything else | Inconclusive |

This verdict speaks about **these ten laws**. A second interval resamples the laws too. Only if that one is also entirely above 0 may the text say that the win should hold for other laws of this kind, which means laws that pass the same screening.

Two limits: each question has its own 95% interval, without a correction for asking two. And with only ten laws, the second interval is a little too narrow when laws differ a lot: in a simulation by the reviewer it covered the truth 92% instead of 95% of the time.

## Decision to approve: 70 seeds instead of 40

Stage D planned 40 seeds for seven arms. With four arms, 70 seeds cost the same 6,160 runs.

What to expect: in tuning, Softmax gave 29% of the budget to the right family, against 20% for an equal split and 84% for the Oracle. The gain is therefore probably small, perhaps around 0.04. That is a rough guess, not a measurement.

How often each choice reaches an answer, calculated from the spread in the saved development logs. The spread of a difference between two runs with the same seed was 0.26 for arms that are alike and 0.36 to 0.42 for arms that are not. This comparison should lie in between:

| | Spread 0.30, 40 seeds | 0.30, **70 seeds** | Spread 0.41, 40 seeds | 0.41, **70 seeds** |
|---|---|---|---|---|
| Win found, true gain 0.03 | 52% | 75% | 31% | 49% |
| Win found, true gain 0.04 | 76% | 94% | 50% | 73% |
| Win found, true gain 0.05 | 92% | 99% | 68% | 90% |
| "Equivalent" found, true gain 0 | 83% | 99% | 37% | 79% |

"Win found" includes wins too small to matter: with spread 0.30, 70 seeds and a true gain of 0.03, about 18 of the 75 points are of that kind.

The stricter interval over laws stays weak in both cases: with a spread of 0.1 between laws and a true gain of 0.05, it confirms a win in only about a third of tests. More seeds do not repair that, only more laws would.

This change is made before any test law result exists. No seeds are added afterwards.

## The run

| Setting | Value |
|---|---|
| Laws | The ten in `BALANCED_TEST`, two per family. Hill is reported, not pooled |
| Noise | 0 and 1% |
| Budget | 100,000 evaluations |
| Seeds | 7000 to 7069, never used |
| Total | 4 arms × 11 laws × 2 × 70 = **6,160 runs, about 3.5 hours** with 8 processes |

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 uv run python -m physlaw.phase4 final --final --seeds $(seq 7000 7069) --budget 100000 --jobs 8 --log FILE
```

Until then, the search, the arms, the settings and the rules above must not change. If one of them has to, this plan needs a new approval before the run.

- **Undecided runs** count as misses in every table. For the two verdicts, the undecided runs of both arms are also set to the worst and to the best case. If the verdict is the same in all three cases, it stands. Otherwise it is "inconclusive". The same holds for the claim about other laws. Nothing is checked again by hand.
- **An error inside one run** does not stop the others. That run gets a row marked as failed and is treated like an undecided one.
- **If the whole command dies** (a process is killed, the computer stops), it starts again with the same seeds and the same code, and this is recorded here. The partial log is not looked at.
- **Any verdict ends phase 4.** Settings, laws and rules are not changed to improve the result.

## Result

| How the budget is split | Clean | 1% noise | Together |
|---|---|---|---|
| Equal split, original operators | 256 of 700 | 86 of 700 | 342 of 1,400 (24.4%) |
| Equal split, own operators | 303 | 100 | 403 (28.8%) |
| Softmax on the scores | 312 | 126 | **438 (31.3%)** |
| Scores plus the fixed rule | 299 | 124 | 423 (30.2%) |

| Question | Difference | 95% interval | Verdict |
|---|---|---|---|
| Softmax − equal split, own operators | +0.025 | +0.001 to +0.049 | **A win too small to matter** |
| Rule − softmax | −0.011 | −0.031 to +0.010 | **Equivalent** |

With the laws resampled too, both intervals contain 0 (−0.027 to +0.078 and −0.041 to +0.019), so nothing is claimed beyond these ten laws.

- **Following the scores helps very little.** The interval only just excludes 0, and the gain is not evenly spread: `pow_two` alone gives +0.19, while three laws lose.
- **The fixed rule adds nothing to the scores.** It sends less budget to the right family (23.7%) than softmax alone (25.9%). An equal split gives 20%.
- **Softmax fails where early scores mislead**, as expected: −0.011 on those five laws, +0.061 on the others. This is only a hint, because the test data itself defines the groups.
- **Softmax against the original equal split** gives +0.069, but +0.044 of that comes from the own operators, not from allocation.

Full output: `results/phase-4-final.txt` and `results/phase-4-final.jsonl`.

## Also reported, without deciding anything

- Recovery per law, per family and per noise level
- Share of the budget that went to the right family, per arm
- Per arm: median evaluations to recovery among recovered runs, and median test error, extrapolation error and formula size over all runs
- **Laws with misleading early scores:** those where, in `uniform_own`, the best score after round 1 belongs to the right family in fewer than 20% of runs. The two questions are shown for these laws and for the others. Ties count as split. The group is defined by the test data itself and can be small, so it only gives hints

## Global Constraints

- Test laws run only with `--final`, and only once.
- No LLM, no network, no cost.
- The search, the arms, the rule and `TUNED` are not changed. Only the report is.
- Long runs write to memory-backed storage first, then the log is copied to `results/`.
- Stage files by name. Never `git add -A`.

## Review Focus

1. The report picks the wrong family or round for the misleading group: checked on rows written by hand.
2. An arm that never recovers a law, or has no formula: medians print `-`, not a crash after 3.5 hours.
3. The misleading group is empty or holds every law: a clear line, not a crash.
4. The report fails after the run: it can be printed again from the log, so the runs are not repeated.
5. The two deciding comparisons are mixed with those for information: they are printed apart.

---

### Task 1: Report

**Files:** Modify `src/physlaw/phase4.py`. Test `tests/test_phase4.py`.

**Produces:**
- `misleading(rows: list[Row], families: dict[str, str]) -> list[str]`, the laws in the group
- `own_share(rows, arm, families) -> float`, the share of evaluations spent on the right family
- `DECIDING = (("softmax", "uniform_own"), ("rule", "softmax"))` and `FOR_INFORMATION`, the four others. `COMPARISONS`, the list with the LLM pairs, is removed: nothing uses it any more
- The interval over laws and seeds, moved out of `pilot.py` into one shared function, with the same numbers for the pilot
- `python -m physlaw.phase4 report` with the same options as `final`, which prints the same report from a finished log. It refuses a log that is not exactly those runs. (Changed while building: from the log alone, a missing arm at the end could not be noticed)

- [x] Failing tests:
  - `test_misleading_uses_round_one_of_uniform_own`: other arms and later rounds change nothing; exactly 20% is not misleading; a tie between two families counts half
  - `test_own_share`: hand-written spending
  - `test_medians_without_any_recovery_or_formula`: prints `-`
  - `test_misleading_group_can_be_empty_or_full`
  - `test_deciding_and_informative_comparisons_are_apart`: the two verdicts come last, in the fixed order
  - `test_general_claim_needs_both_intervals`: a win on two laws only gives a win for these laws and no general claim
  - `test_report_from_log_equals_report_after_the_run`
  - `test_report_refuses_an_incomplete_log`: a missing run, a run that appears twice, a line cut short
  - `test_pilot_interval_is_unchanged`: numbers pinned before the move
- [x] Implement, run the whole suite, commit `extend the final report`.
- [x] Rehearse on development laws with throwaway seeds 9900 and 9901 and a budget of 5,000. It checks the command only and decides nothing.

### Task 2: Review and run

- [x] One fresh review of the report and this plan, because the test laws can be used only once. Fix what matters, commit. (Nothing critical, two important gaps in the rules above, four minor points; all fixed. No test law was run in the review.)
- [x] **Stop. Ask the user to approve the run.** Approved. The code gained the optional editor and the local model since the review. The four arms gave byte-identical output before and after, on development laws.
- [x] Run it once with a clean, committed tree: commit `d65b767`, 3 hours 5 minutes, 6,160 runs, none failed or undecided.
- [x] Recalculate both verdicts from the log with separate code. Same differences, intervals equal to within 0.001.
- [ ] Record the result here, whatever it is, update the design and the study guide, commit.
- [ ] **Stop. Report to the user.** Phase 4 ends.

## Left out on purpose

- Tuning again, or extending the grid: `ε` and `τ` were at its edge, but it was fixed in advance.
- Showing that the Oracle also wins on the test laws. The room was shown on the development laws. If every arm turns out equal here, this test alone cannot say whether these laws had less room.
- LLM arms.
