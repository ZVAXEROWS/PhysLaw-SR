# Phase 1: Genetic Programming Core Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** One genetic programming population that recovers the five simple one-variable laws within a counted evaluation budget.

**Architecture:** Expressions are immutable trees evaluated with NumPy. Every prediction goes through one counter, so budgets are exact. A steady-state population fits constants, scores candidates and tracks its best by validation fitness; a separate module checks symbolic recovery.

**Tech Stack:** Python, NumPy, SciPy, SymPy, pytest, uv

**Spec:** `docs/physlaw-sr-design.md`

**Built, with changes:** the code is the reference where it differs from this plan. Fitting cap 200 evaluations (not 40), population 600 (not 200), λ₀ 0.6 (not 0.2). The recovery check drops a term only if it is negligible at every test point, and reports "undecided" when SymPy fails or takes over 10 s.

## Global Constraints

- One input variable. No LLM, hypotheses, fingerprint, constraints or allocator in this phase.
- One prediction of one expression on one split = one evaluation. Constant fitting counts. Test-split predictions are reporting only and do not count.
- Test data never affects fitting, fitness or selection.
- Fitness is bounded to [0, 1].
- Inside genetic programming: `λ(t) = λ₀·e^(−decay·t)`, `t` = fraction of total budget used. Final selection: fixed λ.
- Operators are not "protected": an invalid domain gives NaN and the candidate is discarded.
- All randomness comes from a passed `numpy.random.Generator`.
- Stage files by name. Never `git add -A`: the sandbox puts placeholder files in the project root.

## Review Focus

1. `x` contains zero or negative values: `log` and `pow` candidates are discarded, no crash (Task 5).
2. `y` is constant: fitness stays finite (Task 3).
3. Budget ends before the first population is built: return the best so far, or `None` (Task 5).
4. An expression has no constants: fitting costs one evaluation and returns it unchanged (Task 4).
5. The search space is so small that every child is a duplicate: the run still ends (Task 5).

## Files

| File | Responsibility |
|---|---|
| `src/physlaw/expr.py` | Tree, evaluation, constants, printing |
| `src/physlaw/tasks.py` | Development laws, data splits |
| `src/physlaw/fitness.py` | Counter, scores, λ schedule |
| `src/physlaw/fitting.py` | Constant fitting |
| `src/physlaw/population.py` | Variation, steady-state loop |
| `src/physlaw/recovery.py` | Symbolic recovery check |
| `src/physlaw/gate.py` | Phase 1 gate command |

Tests mirror these as `tests/test_<name>.py`.

---

### Task 1: Project setup and expression tree

**Files:** Create `pyproject.toml`, `.gitignore`, `src/physlaw/__init__.py`, `src/physlaw/expr.py`, `tests/test_expr.py`

**Produces:**
- `Node(op: str, children: tuple[Node, ...] = (), value: float | None = None)`, frozen dataclass; property `size: int`
- `ARITY = {"add": 2, "sub": 2, "mul": 2, "div": 2, "pow": 2, "exp": 1, "log": 1}`; leaves use ops `"x"` and `"const"`
- `X: Node`, `const(v: float) -> Node`, `node(op: str, *children: Node) -> Node` (raises `ValueError` on unknown op or wrong arity)
- `evaluate(e: Node, x: np.ndarray) -> np.ndarray`, always shaped like `x`
- `get_constants(e) -> np.ndarray`, `set_constants(e, values) -> Node`, both in pre-order
- `skeleton(e) -> str`: infix text with every constant printed as `C`

- [ ] **Step 1: Set up.** Run `git init`. `.gitignore`: `.venv/`, `__pycache__/`, `.pytest_cache/`, `.claude/`. `pyproject.toml`: package `physlaw`, src layout, hatchling, dependencies `numpy scipy sympy`, dev group `pytest`. Then run `UV_LINK_MODE=copy uv sync` (the project is on a different filesystem from the uv cache).

- [ ] **Step 2: Write the failing tests**

```python
E = node("mul", const(2.0), node("exp", node("mul", const(-0.5), X)))

def test_evaluate():
    x = np.array([0.0, 1.0])
    np.testing.assert_allclose(evaluate(E, x), 2 * np.exp(-0.5 * x))

def test_constant_has_shape_of_x():
    assert evaluate(const(3.0), np.zeros(4)).shape == (4,)

def test_constants_round_trip():
    np.testing.assert_array_equal(get_constants(E), [2.0, -0.5])
    np.testing.assert_array_equal(get_constants(set_constants(E, [5.0, 6.0])), [5.0, 6.0])

def test_size_and_skeleton():
    assert E.size == 6
    assert skeleton(E) == skeleton(set_constants(E, [9.0, 9.0]))

def test_invalid_domain_is_nan_without_warning():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert np.isnan(evaluate(node("log", X), np.array([-1.0]))).all()

def test_wrong_arity():
    with pytest.raises(ValueError):
        node("exp", X, X)
```

- [ ] **Step 3:** Run `uv run pytest tests/test_expr.py`. Expected: import error.
- [ ] **Step 4:** Implement `expr.py`.
- [ ] **Step 5:** Run again. Expected: 6 passed.
- [ ] **Step 6: Commit** the files above, `uv.lock` and both docs: `add expression tree`

### Task 2: Laws and data splits

**Files:** Create `src/physlaw/tasks.py`, `tests/test_tasks.py`

**Consumes:** `Node`, `node`, `const`, `X`, `evaluate`

**Produces:**
- `Law(name: str, expr: Node)`; `DEV_LAWS: dict[str, Law]`
- `Split(x: np.ndarray, y: np.ndarray)`; `Data(train, holdout, validation, test: Split)`
- `make_data(law: Law, rng, noise: float = 0.0) -> Data`

| Name | Law |
|---|---|
| `exponential` | `2.5·exp(−0.6x)` |
| `power` | `3·x^1.7` |
| `logarithmic` | `1.2 + 2.3·log(x)` |
| `polynomial` | `0.5x² − 2x + 1` |
| `logistic` | `4 / (1 + 20·exp(−1.5x))` |

Splits: draw 100 uniform points in [0.5, 5]. The 20 with the highest `x` form the inner holdout, so Generalization measures reach beyond the training range. The rest split at random into 60 train and 20 validation. Test has 40 new points in [0.5, 5] and 40 in (5, 7.5]. Noise is Gaussian with sd `noise · std(y)` on every split except test, which stays clean.

- [ ] **Step 1: Write the failing tests**

```python
def test_split_sizes_and_ranges():
    d = make_data(DEV_LAWS["power"], np.random.default_rng(0))
    assert [len(s.x) for s in (d.train, d.holdout, d.validation, d.test)] == [60, 20, 20, 80]
    assert d.holdout.x.min() > max(d.train.x.max(), d.validation.x.max())
    assert (d.test.x > 5).sum() == 40

def test_same_seed_same_data():
    a, b = (make_data(DEV_LAWS["power"], np.random.default_rng(1), 0.1) for _ in range(2))
    np.testing.assert_array_equal(a.train.y, b.train.y)

def test_test_split_is_clean():
    law = DEV_LAWS["power"]
    d = make_data(law, np.random.default_rng(2), noise=0.1)
    np.testing.assert_allclose(d.test.y, evaluate(law.expr, d.test.x))
    assert not np.allclose(d.train.y, evaluate(law.expr, d.train.x))

def test_all_five_laws():
    assert set(DEV_LAWS) == {"exponential", "power", "logarithmic", "polynomial", "logistic"}
```

- [ ] **Step 2:** Run `uv run pytest tests/test_tasks.py`. Expected: import error.
- [ ] **Step 3:** Implement `tasks.py`.
- [ ] **Step 4:** Run again. Expected: 4 passed.
- [ ] **Step 5: Commit:** `add development laws and data splits`

### Task 3: Evaluation counter and fitness

**Files:** Create `src/physlaw/fitness.py`, `tests/test_fitness.py`

**Consumes:** `Node`, `evaluate`, `Split`

**Produces:**
- `BudgetExhausted(Exception)`
- `Counter(limit: int)` with `spent: int`, property `fraction: float`, and `predict(e: Node, x) -> np.ndarray`. It raises `BudgetExhausted` *before* evaluating when `spent == limit`.
- `FitnessConfig` frozen dataclass: `w_accuracy=0.6, w_generalization=0.4, w_physics=0.0, lambda0=0.2, decay=3.0, lambda_fixed=0.05, max_size=30`
- `nmse(pred, y, scale: float) -> float`: MSE / `scale`; `inf` if any prediction is non-finite
- `y_scale(train: Split) -> float`: variance of `train.y`, or 1.0 if that is 0. Used for every split.
- `accuracy(err: float) -> float`: `clip(−log10(max(err, 1e−8)) / 8, 0, 1)`. The log scale keeps a close approximation from tying with the exact law.
- `base_score(acc, gen, cfg, physics=0.0) -> float`: weighted sum
- `lambda_at(t: float, cfg) -> float`
- `penalized(base: float, size: int, lam: float, cfg) -> float`: `clip(base − lam · size / max_size, 0, 1)`

`w_physics` is 0 because PhysicsScore arrives with constraints in phase 2.

- [ ] **Step 1: Write the failing tests**

```python
CFG = FitnessConfig()

def test_counter_stops_exactly_at_limit():
    c = Counter(2)
    c.predict(X, np.ones(3)); c.predict(X, np.ones(3))
    with pytest.raises(BudgetExhausted):
        c.predict(X, np.ones(3))
    assert c.spent == 2 and c.fraction == 1.0

def test_accuracy_scale():
    assert accuracy(1.0) == 0.0
    assert accuracy(1e-4) == pytest.approx(0.5)
    assert accuracy(0.0) == 1.0
    assert accuracy(float("inf")) == 0.0

def test_nonfinite_prediction_is_infinite_error():
    assert nmse(np.array([np.nan, 1.0]), np.ones(2), 1.0) == float("inf")

def test_constant_target_is_finite():
    s = Split(np.arange(3.0), np.full(3, 7.0))
    assert y_scale(s) == 1.0

def test_lambda_decays():
    assert lambda_at(0.0, CFG) == pytest.approx(0.2)
    assert lambda_at(1.0, CFG) == pytest.approx(0.2 * math.exp(-3))

def test_penalized_is_bounded_and_prefers_small():
    assert penalized(0.0, 30, 0.2, CFG) == 0.0
    assert penalized(0.9, 5, 0.05, CFG) > penalized(0.9, 9, 0.05, CFG)
```

- [ ] **Step 2:** Run `uv run pytest tests/test_fitness.py`. Expected: import error.
- [ ] **Step 3:** Implement `fitness.py`.
- [ ] **Step 4:** Run again. Expected: 6 passed.
- [ ] **Step 5: Commit:** `add evaluation counter and fitness`

### Task 4: Constant fitting

**Files:** Create `src/physlaw/fitting.py`, `tests/test_fitting.py`

**Consumes:** `Counter`, `BudgetExhausted`, `Split`, `nmse`, `y_scale`, `get_constants`, `set_constants`

**Produces:** `fit_constants(e: Node, train: Split, counter: Counter, max_evals: int = 40) -> tuple[Node, float]`, returning the best expression seen and its train NMSE.

Use `scipy.optimize.least_squares(method="trf")`. Its `nfev` leaves out finite-difference calls, so do not rely on it: the residual function calls `counter.predict`, tracks the best constants, and raises a private exception after `max_evals` calls. Catch that one; let `BudgetExhausted` propagate. Replace non-finite residuals with `1e6`. If the starting point is non-finite, return `(e, inf)` after one evaluation.

- [ ] **Step 1: Write the failing tests**

```python
X_TRAIN = np.linspace(0.5, 4, 30)
TRAIN = Split(X_TRAIN, 2.5 * np.exp(-0.6 * X_TRAIN))

def exp_law(a, b):
    return node("mul", const(a), node("exp", node("mul", const(b), X)))

def test_recovers_constants():
    fitted, err = fit_constants(exp_law(1.0, -0.1), TRAIN, Counter(1000), max_evals=200)
    np.testing.assert_allclose(get_constants(fitted), [2.5, -0.6], rtol=1e-3)
    assert err < 1e-6

def test_respects_max_evals():
    c = Counter(1000)
    fit_constants(exp_law(1.0, -0.1), TRAIN, c, max_evals=10)
    assert c.spent <= 10

def test_no_constants_costs_one():
    c = Counter(10)
    fitted, _ = fit_constants(X, TRAIN, c)
    assert fitted == X and c.spent == 1

def test_invalid_start():
    c = Counter(10)
    _, err = fit_constants(node("log", const(-1.0)), TRAIN, c)
    assert err == float("inf") and c.spent == 1

def test_budget_exhaustion_propagates():
    with pytest.raises(BudgetExhausted):
        fit_constants(exp_law(1.0, -0.1), TRAIN, Counter(3))
```

- [ ] **Step 2:** Run `uv run pytest tests/test_fitting.py`. Expected: import error.
- [ ] **Step 3:** Implement `fitting.py`.
- [ ] **Step 4:** Run again. Expected: 5 passed.
- [ ] **Step 5: Commit:** `add counted constant fitting`

### Task 5: Steady-state population

**Files:** Create `src/physlaw/population.py`, `tests/test_population.py`

**Consumes:** everything produced by Tasks 1–4

**Produces:**
- `random_tree(rng, operators: tuple[str, ...], max_depth: int = 4) -> Node`
- `crossover(a, b, rng) -> Node`, `mutate(e, rng, operators) -> Node`
- `Individual(expr: Node, base: float, val_fitness: float)`, frozen
- `SearchConfig`: `population_size=200, tournament=5, p_crossover=0.5, duplicate_tries=50`
- `Population(data: Data, counter: Counter, rng, operators=tuple(ARITY), search=SearchConfig(), fit=FitnessConfig(), seeds: tuple[Node, ...] = ())` with `run() -> None`, `best: Individual | None`, `history: list[tuple[int, Individual]]`

Rules:
- `mutate` picks one of four with equal chance: replace a subtree, swap an operator for one of equal arity, scale one constant by a log-normal factor, replace a node with one of its children. If the choice does not apply, replace a subtree.
- Scoring a candidate: fit constants on train, then one prediction on holdout and one on validation. Discard it if any error is infinite.
- `val_fitness = penalized(accuracy(validation NMSE), size, lambda_fixed, cfg)`. `best` is the highest `val_fitness` ever seen, even if that individual is later replaced. `history` gets `(counter.spent, individual)` on each improvement.
- Fill the population with `seeds`, then random trees. After that, each step makes one child from tournament winners and replaces the loser of a second tournament if the child is fitter.
- Tournaments compare `penalized(base, size, lambda_at(counter.fraction))`, computed at comparison time because λ changes.
- Reject children larger than `max_size` or with a skeleton already in the population, before spending anything. After `duplicate_tries` rejections, score a random tree within `max_size` even if it is a duplicate.
- `run()` loops until `BudgetExhausted`, catches it and returns. The unfinished candidate is dropped.

`max_depth=4` gives at most 31 nodes, so the size check also applies to random trees; redraw when one is too large.

- [ ] **Step 1: Write the failing tests**

```python
SMALL = SearchConfig(population_size=30)

def run(law="exponential", budget=5000, seed=0, data=None, **kw):
    data = data or make_data(DEV_LAWS[law], np.random.default_rng(seed))
    p = Population(data, Counter(budget), np.random.default_rng(seed), search=SMALL, **kw)
    p.run()
    return p

def test_spends_budget_exactly():
    assert run().counter.spent == 5000

def test_deterministic():
    assert run().best == run().best

def test_history_improves_and_ends_at_best():
    h = run().history
    scores = [i.val_fitness for _, i in h]
    assert scores == sorted(scores) and h[-1][1] == run().best

def test_max_size_respected():
    assert all(i.expr.size <= 30 for i in run().individuals)

def test_seed_expression_is_used():
    assert run(seeds=(DEV_LAWS["exponential"].expr,)).best.val_fitness > 0.95

def test_tiny_budget_returns_none():
    assert run(budget=1).best is None

def test_non_positive_x():
    x = np.linspace(-2, 2, 40)
    s = Split(x, x**2)
    assert run(data=Data(s, s, s, s)).best is not None

def test_tiny_search_space_ends():
    p = run(operators=("add",), budget=2000)
    assert p.counter.spent == 2000

def test_test_split_is_never_used():
    d = make_data(DEV_LAWS["power"], np.random.default_rng(0))
    bad = dataclasses.replace(d, test=Split(d.test.x, d.test.y * np.nan))
    assert run(data=d).best == run(data=bad).best
```

`Population` therefore also exposes `counter` and `individuals: list[Individual]`.

- [ ] **Step 2:** Run `uv run pytest tests/test_population.py`. Expected: import error.
- [ ] **Step 3:** Implement `population.py`.
- [ ] **Step 4:** Run again. Expected: 9 passed.
- [ ] **Step 5: Commit:** `add steady-state population`

### Task 6: Recovery check

**Files:** Create `src/physlaw/recovery.py`, `tests/test_recovery.py`

**Consumes:** `Node`, `evaluate`, `nmse`, `Law`, `Split`

**Produces:** `is_recovered(e: Node, law: Law, test: Split) -> bool`

Algorithm, in order:
1. If NMSE on the clean test split (scaled by the variance of `test.y`) is above `1e-2`, return `False`. This keeps SymPy away from poor candidates.
2. Convert both trees to SymPy, with `x` declared positive when `test.x.min() > 0`.
3. Normalize: rewrite `c**f(x)` (c > 0) as `exp(f(x)·log c)`; snap numeric exponents within `1e-3` of an integer to that integer; `expand` including logs and powers; `powsimp`; then drop additive terms whose largest absolute value on `test.x` is under `1e-3` of the whole expression's largest absolute value.
4. Match the normal forms, and also the normal forms of the *reciprocals*. The second handles the logistic law, whose reciprocal is a plain sum. Either match is enough.

```python
def same(a, b) -> bool:
    if a.is_number and b.is_number:
        return math.isclose(float(a), float(b), rel_tol=1e-2)
    (ca, ra), (cb, rb) = a.as_coeff_Mul(), b.as_coeff_Mul()
    if ca != 1 or cb != 1:
        return math.isclose(float(ca), float(cb), rel_tol=1e-2) and same(ra, rb)
    if a.func != b.func or len(a.args) != len(b.args):
        return False
    if a.is_Add or a.is_Mul:
        return any(all(map(same, a.args, p)) for p in itertools.permutations(b.args))
    return all(map(same, a.args, b.args))
```

Return `False` from `same` for sums or products with more than 6 arguments, so permutations stay cheap. If normalization gives a non-real or undefined result, return `False`.

- [ ] **Step 1: Write the failing tests.** `C = const`; `check(name, e)` builds data with seed 0 and calls `is_recovered`.

```python
def test_every_law_matches_itself():
    assert all(check(n, law.expr) for n, law in DEV_LAWS.items())

def test_exponential_with_constant_inside():
    e = node("exp", node("add", C(math.log(2.5)), node("mul", C(-0.6), X)))
    assert check("exponential", e)

def test_exponential_as_power_of_constant():
    assert check("exponential", node("mul", C(2.5), node("pow", C(math.exp(-0.6)), X)))

def test_log_with_scaled_argument():
    e = node("mul", C(2.3), node("log", node("mul", C(math.exp(1.2 / 2.3)), X)))
    assert check("logarithmic", e)

def test_polynomial_horner_form():
    e = node("add", C(1.0), node("mul", X, node("add", C(-2.0), node("mul", C(0.5), X))))
    assert check("polynomial", e)

def test_logistic_rescaled():
    # 0.2 / (0.05 + exp(-1.5 x))
    e = node("div", C(0.2), node("add", C(0.05), node("exp", node("mul", C(-1.5), X))))
    assert check("logistic", e)

def test_constant_tolerance():
    assert check("power", node("mul", C(3.01), node("pow", X, C(1.7))))
    assert not check("power", node("mul", C(3.1), node("pow", X, C(1.7))))

def test_accurate_but_wrong_form_is_rejected():
    e = node("add", DEV_LAWS["power"].expr, node("mul", C(0.5), node("log", X)))
    assert not check("power", e)
```

- [ ] **Step 2:** Run `uv run pytest tests/test_recovery.py`. Expected: import error.
- [ ] **Step 3:** Implement `recovery.py`.
- [ ] **Step 4:** Run again. Expected: 8 passed. If a true equivalent fails, fix the normalization; do not loosen the tolerances.
- [ ] **Step 5: Commit:** `add symbolic recovery check`

### Task 7: Phase 1 gate

**Files:** Create `src/physlaw/gate.py`, `tests/test_gate.py`

**Consumes:** `DEV_LAWS`, `make_data`, `Counter`, `Population`, `is_recovered`, `skeleton`

**Produces:**
- `RunResult(law: str, seed: int, recovered: bool, evals_to_recovery: int | None, expression: str)`
- `run_one(law: str, seed: int, budget: int, noise: float = 0.0) -> RunResult`
- `gate_passes(results: list[RunResult]) -> bool`
- Command: `python -m physlaw.gate --seeds 0 1 2 --budget 500000`. `--seeds` is required with no default, because the seed count is not set yet. `--budget` defaults to 500000.

Rules:
- `recovered` judges only the final `best`. `evals_to_recovery` is the first `history` entry that passes the check, and is `None` when `recovered` is false. Phase 2 compares against it.
- The gate passes when **every** law is recovered in more than half of the given seeds.
- Data and search use separate generators: `np.random.default_rng([seed, 0])` and `np.random.default_rng([seed, 1])`.
- Print one line per run and a per-law recovery rate. Exit code 0 on pass, 1 on fail.

- [ ] **Step 1: Write the failing tests**

```python
def r(law, seed, ok):
    return RunResult(law, seed, ok, 10 if ok else None, "x")

def test_gate_needs_majority_for_every_law():
    good = [r(law, s, s < 2) for law in DEV_LAWS for s in range(3)]
    assert gate_passes(good)
    assert not gate_passes([r("power", 0, True)])          # other laws missing
    assert not gate_passes([r(x.law, x.seed, x.recovered and x.law != "logistic") for x in good])

def test_half_is_not_a_majority():
    assert not gate_passes([r(law, s, s == 0) for law in DEV_LAWS for s in range(2)])

def test_seeds_are_required():
    with pytest.raises(SystemExit):
        main([])

def test_run_one_is_consistent():
    res = run_one("power", seed=0, budget=3000)
    assert res.recovered == (res.evals_to_recovery is not None)
```

So the command entry point is `main(argv: list[str] | None = None) -> int`.

- [ ] **Step 2:** Run `uv run pytest tests/test_gate.py`. Expected: import error.
- [ ] **Step 3:** Implement `gate.py`.
- [ ] **Step 4:** Run `uv run pytest`. Expected: 42 passed.
- [ ] **Step 5: Commit:** `add phase 1 gate`
- [ ] **Step 6: Run the gate** with seeds chosen by the project owner. Report the full table, pass or fail. If a law fails, investigate that law; do not change the tolerances, the laws or the pass rule to get a pass.
