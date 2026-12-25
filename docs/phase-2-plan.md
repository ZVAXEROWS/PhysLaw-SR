# Phase 2: Fingerprint, Operator Weights and Constraints Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Describe the data before the search, use that to favor likely operators, and reject formulas that break known domain laws.

**Architecture:** `fingerprint.py` measures shape from the train split. `search_space.py` turns it into operator weights with logged reasons. `constraints.py` checks a fitted formula on a grid. The population takes both as optional inputs, so phase 1 behavior stays available as the baseline.

**Tech Stack:** Python, NumPy, SciPy, SymPy, pytest, uv (nothing new)

**Spec:** `docs/physlaw-sr-design.md`, layers 1, 2, 3 and 6

## Design change to approve

The design says *whitelist*: unlikely operators are removed. This plan makes them **10 times rarer** instead. Trial on scratch code, 8 seeds per law, clean data, 40,000 evaluations:

| Operators | Evaluations compared with phase 1 (four easy laws) | `1.5·x·log(x)` found |
|---|---|---|
| All equal (phase 1) | 1.00 | 8/8 |
| Unlikely ones removed | 0.63 (95% interval 0.35–1.14) | 0/8 |
| Unlikely ones 10× rarer | 0.47 (0.26–0.84) | 6/8 |

On random `c·x·log(x)` laws the rules below wrongly mark `log` as unlikely in about 9 of 10 cases. Removing it makes the law impossible to find; making it rare only slows the search.

## What to expect

- **Clean data:** a real gain, as above.
- **1% noise:** probably no gain from operators. The removal version gave a ratio of 0.99 (0.63–1.54), because the fingerprint often answers "unclear" and changes nothing.
- **Constraints:** almost no effect on clean data and a small one at 1% noise. They cost one evaluation per candidate that fits. They are built because later phases need them, not because they speed up phase 2.

## Global Constraints

- One input variable. No LLM, hypotheses or allocator in this phase.
- The fingerprint reads the **train split only**.
- Constraints come from the task definition, never from the fingerprint or an LLM.
- A constraint check is one prediction on a grid, so it costs one evaluation.
- With no weights and no constraints, `Population` must behave exactly as in phase 1.
- Every operator keeps a weight above 0.
- All randomness comes from a passed `numpy.random.Generator`.
- Stage files by name. Never `git add -A`.
- Do not use seeds 200–219, 300–307, 400–407 or 500–507 for the gate. They were used to choose the rules.

## Review Focus

1. Repeated or unsorted `x`: the spline needs distinct, increasing values (Task 1).
2. `x` at or below zero: no `log(x)` features and no crash (Task 1).
3. Constant `y`, or fewer than 8 distinct points: verdict "unclear", all weights equal (Tasks 1 and 2).
4. Constraints that almost no candidate can meet: the run still ends within budget (Task 4).
5. A formula that is invalid somewhere on the constraint grid: rejected, not passed (Task 3).

## Files

| File | Change |
|---|---|
| `src/physlaw/fingerprint.py` | New: shape measurements |
| `src/physlaw/search_space.py` | New: verdict, weights, reasons |
| `src/physlaw/constraints.py` | New: hard and soft rules |
| `src/physlaw/tasks.py` | `Law` gains `constraints` |
| `src/physlaw/fitness.py` | PhysicsScore joins the base score |
| `src/physlaw/population.py` | Accepts constraints |
| `src/physlaw/gate.py` | Shared search-and-judge function |
| `src/physlaw/phase2.py` | New: four-arm comparison and gate |

---

### Task 1: Fingerprint

**Files:** Create `src/physlaw/fingerprint.py`, `tests/test_fingerprint.py`

**Consumes:** `Split`

**Produces:** `measure(train: Split) -> Fingerprint`, and `Fingerprint`, a frozen dataclass:

| Field | Meaning |
|---|---|
| `direction: int` | 1 rising, −1 falling, 0 if `f'` changes sign |
| `inflects: float` | Share of the grid where `f''` has the minority sign |
| `curvature_spread: float` | `std(f'') / abs(mean(f''))`; near 0 for a quadratic |
| `misfit_x: float \| None` | RMS error of a straight line through `ln\|f'\|` against `x`; near 0 for an exponential |
| `misfit_log_x: float \| None` | The same against `ln x`; near 0 for a power law or logarithm |
| `slope_log_x: float \| None` | Slope of that line: −1 for a logarithm, `p − 1` for `x^p` |
| `periodicity: float` | Share of FFT power in the strongest frequency |
| `usable: bool` | False when there is too little to measure |

`ln|f'|` is used instead of plain log-log because it ignores a constant offset in `y`.

Method:
1. Sort by `x` and average `y` at repeated `x`. With fewer than 8 distinct points, or constant `y`, return `usable=False`, zeros and `None`s.
2. Fit `scipy.interpolate.make_smoothing_spline` (smoothness by cross-validation). Take `f'` and `f''` on 50 even points between the 8% and 92% quantiles of `x`, because spline derivatives are poor at the ends.
3. The three `ln` fields are `None` when `direction == 0`. The two `log_x` fields are also `None` when any grid `x ≤ 0`.
4. For `periodicity`, interpolate the data onto 64 even points, subtract a quadratic fit, and take the largest squared FFT magnitude divided by the sum, leaving out frequency 0. It is recorded only: no operator is periodic yet.

- [ ] **Step 1: Write the failing tests**

```python
def fp(law, noise=0.0, seed=0):
    return measure(make_data(DEV_LAWS[law], np.random.default_rng(seed), noise).train)

def test_exponential_is_straight_in_x():
    f = fp("exponential")
    assert f.direction == -1 and f.misfit_x < 0.01 < f.misfit_log_x

def test_power_and_log_are_straight_in_log_x():
    p, l = fp("power"), fp("logarithmic")
    assert p.misfit_log_x < 0.01 and p.slope_log_x == pytest.approx(0.7, abs=0.02)
    assert l.misfit_log_x < 0.01 and l.slope_log_x == pytest.approx(-1.0, abs=0.02)

def test_polynomial_turns_with_constant_curvature():
    f = fp("polynomial")
    assert f.direction == 0 and f.misfit_x is None and f.curvature_spread < 0.05

def test_logistic_inflects():
    assert fp("logistic").inflects > 0.2

def test_offset_in_y_changes_nothing():
    t = make_data(DEV_LAWS["exponential"], np.random.default_rng(0)).train
    assert measure(Split(t.x, t.y + 100)).misfit_x == pytest.approx(measure(t).misfit_x, abs=1e-3)

def test_periodicity():
    x = np.linspace(0.5, 5, 60)
    assert measure(Split(x, np.sin(6 * x))).periodicity > 0.5

def test_unsorted_and_repeated_x():
    t = make_data(DEV_LAWS["power"], np.random.default_rng(0)).train
    order = np.random.default_rng(1).permutation(60)
    messy = Split(np.r_[t.x[order], t.x[:5]], np.r_[t.y[order], t.y[:5]])
    assert measure(messy) == measure(t)

def test_non_positive_x():
    x = np.linspace(-2, 2, 40)
    f = measure(Split(x, np.exp(x)))
    assert f.usable and f.misfit_log_x is None and f.misfit_x < 0.01

def test_too_little_to_measure():
    x = np.linspace(1, 2, 60)
    assert not measure(Split(x, np.full(60, 0.1))).usable
    assert not measure(Split(x[:5], x[:5])).usable
```

- [ ] **Step 2:** Run `uv run pytest tests/test_fingerprint.py`. Expected: import error.
- [ ] **Step 3:** Implement `fingerprint.py`.
- [ ] **Step 4:** Run again. Expected: 9 passed.
- [ ] **Step 5: Commit:** `add fingerprint`

### Task 2: Operator weights

**Files:** Create `src/physlaw/search_space.py`, `tests/test_search_space.py`

**Consumes:** `Fingerprint`, `measure`, `ARITY`

**Produces:**
- `SearchSpace(verdict: str, weights: dict[str, int], reasons: dict[str, str])`, frozen, with `operators: tuple[str, ...]`, in which each operator is repeated by its weight
- `choose_operators(f: Fingerprint) -> SearchSpace`
- Constants: `STRAIGHT = 0.06`, `CLEARLY_BETTER = 0.6`, `LOG_SLOPE_MARGIN = 0.15`, `QUADRATIC_SPREAD = 0.35`, `LIKELY = 10`, `UNLIKELY = 1`

`Population` already draws operators uniformly from a tuple, so repeating names is all it takes to apply weights.

First matching rule wins:

| Verdict | Condition | Unlikely operators |
|---|---|---|
| `exponential-like` | `misfit_x < STRAIGHT` and `misfit_x < CLEARLY_BETTER · misfit_log_x` | `log` |
| `logarithm-like` | `misfit_log_x < STRAIGHT`, `misfit_log_x < CLEARLY_BETTER · misfit_x`, and `slope_log_x` within `LOG_SLOPE_MARGIN` of −1 | `exp` |
| `power-like` | The same two misfit conditions, any other slope | `exp`, `log` |
| `quadratic-like` | `curvature_spread < QUADRATIC_SPREAD` | `exp`, `log` |
| `unclear` | Otherwise, or `usable` is false | none |

A misfit condition that needs a `None` value is false. `add`, `sub`, `mul`, `div` and `pow` are always likely. `reasons` has one entry per operator, naming the verdict and the measured numbers behind it.

- [ ] **Step 1: Write the failing tests**

```python
def space(law, noise=0.0, seed=0):
    return choose_operators(measure(make_data(DEV_LAWS[law], np.random.default_rng(seed), noise).train))

@pytest.mark.parametrize("law, verdict, unlikely", [
    ("exponential", "exponential-like", {"log"}),
    ("logarithmic", "logarithm-like", {"exp"}),
    ("power", "power-like", {"exp", "log"}),
    ("polynomial", "quadratic-like", {"exp", "log"}),
    ("logistic", "unclear", set()),
])
def test_verdicts_on_clean_laws(law, verdict, unlikely):
    s = space(law)
    assert s.verdict == verdict
    assert {o for o, w in s.weights.items() if w == UNLIKELY} == unlikely

def test_no_operator_is_ever_removed():
    for law in DEV_LAWS:
        for noise in (0.0, 0.1):
            assert set(space(law, noise).operators) == set(ARITY)

def test_operators_repeat_by_weight():
    s = space("exponential")
    assert s.operators.count("exp") == LIKELY and s.operators.count("log") == UNLIKELY

def test_every_operator_has_a_reason():
    s = space("power")
    assert set(s.reasons) == set(ARITY) and all(s.reasons.values())

def test_unusable_data_is_unclear():
    s = choose_operators(measure(Split(np.linspace(1, 2, 60), np.full(60, 3.0))))
    assert s.verdict == "unclear" and set(s.weights.values()) == {LIKELY}
```

- [ ] **Step 2:** Run `uv run pytest tests/test_search_space.py`. Expected: import error.
- [ ] **Step 3:** Implement `search_space.py`.
- [ ] **Step 4:** Run again. Expected: 9 passed.
- [ ] **Step 5: Commit:** `add operator weights`

### Task 3: Constraints

**Files:** Create `src/physlaw/constraints.py`, `tests/test_constraints.py`; modify `src/physlaw/tasks.py`

**Produces:**
- `Constraints(hard: tuple[str, ...] = (), soft: tuple[str, ...] = (), low: float = 0.5, high: float = 7.5)`, frozen. Rule names: `"positive"`, `"increasing"`, `"decreasing"`; any other name raises `ValueError`.
- `Constraints.grid -> np.ndarray`: 50 even points from `low` to `high`
- `Constraints.allows(values: np.ndarray) -> bool`: every value is finite and every hard rule holds at every point
- `Constraints.physics_score(values) -> float | None`: mean over soft rules of the share of points (or steps) that obey; `None` with no soft rules
- `Law.constraints: Constraints = Constraints()`

A step counts as rising if it is at least `−1e-9 · ptp(values)`, so rounding cannot reject a flat stretch; falling mirrors this.

`low` and `high` are the range where the law is declared to hold. It includes the extrapolation range. That is domain knowledge, not leakage, because no `y` value from the test split is used.

| Law | Hard rules |
|---|---|
| exponential | positive, decreasing |
| power, logistic | positive, increasing |
| logarithmic | increasing |
| polynomial | none |

No development law has a soft rule. Soft rules are built and tested because the design's PhysicsScore needs them.

- [ ] **Step 1: Write the failing tests**

```python
def test_hard_rules():
    c = Constraints(hard=("positive", "decreasing"))
    assert c.allows(np.array([3.0, 2.0, 1.0]))
    assert not c.allows(np.array([3.0, 2.0, 2.5]))
    assert not c.allows(np.array([1.0, 0.0, -1.0]))

def test_invalid_point_is_rejected_even_without_rules():
    assert not Constraints().allows(np.array([1.0, np.nan]))

def test_rounding_does_not_break_a_flat_stretch():
    assert Constraints(hard=("increasing",)).allows(np.array([0.0, 1.0, 1.0 - 1e-12]))

def test_physics_score():
    assert Constraints().physics_score(np.ones(3)) is None
    s = Constraints(soft=("positive",)).physics_score(np.array([1.0, 1.0, -1.0, -1.0]))
    assert s == 0.5

def test_unknown_rule():
    with pytest.raises(ValueError):
        Constraints(hard=("convex",))

def test_every_development_law_obeys_its_own_constraints():
    for law in DEV_LAWS.values():
        assert law.constraints.allows(evaluate(law.expr, law.constraints.grid))
```

- [ ] **Step 2:** Run `uv run pytest tests/test_constraints.py`. Expected: import error.
- [ ] **Step 3:** Implement `constraints.py` and extend `Law`.
- [ ] **Step 4:** Run `uv run pytest tests/test_constraints.py tests/test_tasks.py`. Expected: 10 passed.
- [ ] **Step 5: Commit:** `add constraints`

### Task 4: Constraints and PhysicsScore in the search

**Files:** Modify `src/physlaw/population.py`, `src/physlaw/fitness.py`; test in `tests/test_population.py`, `tests/test_fitness.py`

**Produces:**
- `Population(..., constraints: Constraints | None = None)`
- `base_score(acc, gen, cfg, physics: float | None = None)`: unchanged when `physics` is `None`, otherwise `(1 − w_physics) · (w_accuracy·acc + w_generalization·gen) + w_physics · physics`
- `FitnessConfig.w_physics` default becomes `0.1`. The mix keeps the score within [0, 1].

In `_score`, after a finite train error: if `constraints` is given and has any rule, spend one `counter.predict` on `constraints.grid`, and discard the candidate when `allows` is false. Do this before the holdout and validation predictions. With no rules, spend nothing.

- [ ] **Step 1: Write the failing tests**

```python
# tests/test_fitness.py
def test_physics_joins_only_when_present():
    assert base_score(1.0, 1.0, CFG) == pytest.approx(1.0)
    assert base_score(1.0, 1.0, CFG, physics=0.0) == pytest.approx(0.9)
    assert base_score(1.0, 1.0, CFG, physics=1.0) == pytest.approx(1.0)

# tests/test_population.py
def test_every_kept_formula_obeys_the_hard_rules():
    c = DEV_LAWS["exponential"].constraints
    p = run(constraints=c)
    assert p.individuals
    assert all(c.allows(evaluate(i.expr, c.grid)) for i in [*p.individuals, p.best])

def test_empty_constraints_change_nothing():
    assert run(constraints=Constraints()).history == run().history

def test_constraint_checks_are_charged():
    seen = []
    c = Constraints(hard=("positive",))
    data = make_data(DEV_LAWS["exponential"], np.random.default_rng(0))
    p = Population(data, Counter(3000), np.random.default_rng(0), search=SMALL, constraints=c)
    real = p.counter.predict
    p.counter.predict = lambda e, x: (seen.append(len(x)), real(e, x))[1]
    p.run()
    assert seen.count(50) > 0 and p.counter.spent == 3000

def test_run_ends_when_almost_nothing_is_allowed():
    c = Constraints(hard=("increasing", "decreasing", "positive"))
    p = run(operators=("exp",), budget=1000, constraints=c)
    assert p.counter.spent == 1000
```

In the last test only constant positive formulas are allowed.

- [ ] **Step 2:** Run `uv run pytest tests/test_population.py tests/test_fitness.py`. Expected: the 5 new tests fail.
- [ ] **Step 3:** Implement the changes.
- [ ] **Step 4:** Run `uv run pytest`. Expected: 91 passed.
- [ ] **Step 5: Commit:** `apply constraints in the search`

### Task 5: Phase 2 gate

**Files:** Create `src/physlaw/phase2.py`, `tests/test_phase2.py`; modify `src/physlaw/gate.py`

**Produces:**
- `gate.search_and_judge(law, seed, data, budget, operators=tuple(ARITY), constraints=None) -> RunResult`, split out of `run_one`, which then calls it with the defaults
- `ARMS = ("phase1", "operators", "constraints", "both")`
- `run_arm(arm, law, seed, noise, budget) -> RunResult`. All arms share the same data and search seeds as `run_one`.
- `paired_interval(differences: dict[str, list[float]], rng, level: float = 0.975) -> tuple[float, float, float]`: mean, low and high. Bootstrap with 10,000 resamples, drawing seeds within each law and weighting laws equally.
- `gate_passes(speed: tuple, noisy: tuple) -> bool`
- Command: `python -m physlaw.phase2 --seeds ... --budget 500000 --jobs 4`. `--seeds` is required with no default. Exit code 0 on pass, 1 on fail.

**Gate, fixed now.** Compare `both` with `phase1` on all five laws, paired by law and seed. It passes if at least one holds:

1. **Faster on clean data:** the interval of `ln(evaluations_both / evaluations_phase1)` lies entirely below 0. A missed run counts as the full budget.
2. **Better under 1% noise:** the interval of `recovered_both − recovered_phase1` lies entirely above 0.

Each uses a 97.5% interval because there are two chances to pass. The design's condition that no true operator is dropped holds by construction, and Task 2 tests it.

Print, for each noise level and arm: recovery per law, and the geometric mean of evaluations. `operators` and `constraints` are there to show where a gain comes from; they do not decide the gate. For each law, also print the verdicts the fingerprint gave.

- [ ] **Step 1: Write the failing tests**

```python
def test_phase1_arm_is_exactly_phase_1():
    assert run_arm("phase1", "power", 0, 0.0, 3000) == run_one("power", 0, 3000)

def test_all_arms_run():
    for arm in ARMS:
        assert run_arm(arm, "exponential", 0, 0.01, 2000).law == "exponential"

def test_interval_covers_the_mean_and_weights_laws_equally():
    mean, low, high = paired_interval({"a": [1.0] * 9, "b": [0.0]}, np.random.default_rng(0))
    assert mean == pytest.approx(0.5) and low <= mean <= high

def test_gate_rule():
    assert gate_passes((-0.7, -1.2, -0.1), (0.0, -0.1, 0.1))   # faster
    assert gate_passes((0.0, -0.3, 0.3), (0.2, 0.05, 0.4))     # better under noise
    assert not gate_passes((-0.7, -1.5, 0.1), (0.1, -0.1, 0.3))
    assert not gate_passes((0.5, 0.1, 0.9), (-0.2, -0.4, -0.1))

def test_seeds_are_required():
    with pytest.raises(SystemExit):
        main([])
```

- [ ] **Step 2:** Run `uv run pytest tests/test_phase2.py`. Expected: import error.
- [ ] **Step 3:** Implement `phase2.py` and the `gate.py` split.
- [ ] **Step 4:** Run `uv run pytest`. Expected: 96 passed.
- [ ] **Step 5: Commit:** `add phase 2 gate`
- [ ] **Step 6: Run the gate** with seeds chosen by the project owner. Report the full table, pass or fail. If it fails, find the cause; do not change the rule, the laws or the thresholds to get a pass.

## Gate result: FAIL

Seeds 0 to 7, 500,000 evaluations, code at commit `f944a11`. Full output: [results/phase-2-gate.txt](../results/phase-2-gate.txt).

| Phase 2 (`both`) against phase 1 | Result | 97.5% interval | Needed |
|---|---|---|---|
| Evaluations, clean data | 0.66 | 0.40 to 1.15 | all below 1 |
| Recovery, 1% noise | +0.03 | −0.07 to +0.12 | all above 0 |

- The number of evaluations varies so much between seeds that eight cannot confirm the clean speedup.
- On clean data the speedup comes from operator weights: 0.61 alone (0.36 to 1.05). Constraints alone gave 0.96 (0.87 to 1.06).
- On clean data all 32 `phase1` runs on the four easy laws recovered the law while the population was still being filled with random formulas (about 30,000 evaluations). The same holds for `both`. Those laws do not test evolution.

After the run, a review found that an "unclear" verdict changed the random stream although it should change nothing. This is fixed. It added noise to the comparison but does not explain the failure, and the gate was not rerun.

## Left out on purpose

- **A periodic operator.** `periodicity` is recorded, but no hypothesis needs `sin` yet.
- **Rules for shifted logs, `x·log(x)` and other mixed laws.** The verdict can be wrong on them. The search is slower there but not blocked.
- **Experiment A and B.** A stays on its own branch and B is closed.
