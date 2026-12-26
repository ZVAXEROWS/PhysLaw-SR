import json

import numpy as np
import pytest

from physlaw import baselines
from physlaw.baselines import FormulaAdvisor, FormulaConfig, llmsr, parse, pysr, search_split
from physlaw.expr import evaluate, skeleton, to_text
from physlaw.local import LocalClient, ServerError
from physlaw.recovery import is_recovered
from physlaw.tasks import LAWS, make_data

LAW = LAWS["exp_line"]


@pytest.fixture
def data():
    return make_data(LAW, np.random.default_rng([9900, 0]), 0.0)


@pytest.mark.parametrize("text, expected", [
    ("C * exp(C * x) + C", "((1 * exp((1 * x))) + 1)"),
    ("(x ^ 2.5) / 3.0", "((x ** 2.5) / 3)"),
    ("-2.0 * x - log(x)", "((-2 * x) - log(x))"),
    ("-x", "(-1 * x)"), ("+x", "x"), ("x ** -1.5", "(x ** -1.5)"), ("1.2e-3", "0.0012"),
])
def test_parse(text, expected):
    assert to_text(parse(text)) == expected


@pytest.mark.parametrize("text", [
    "", "y", "x.real", "sin(x)", "exp(x, x)", "exp", "x if x else x", "__import__('os')",
    "x; x", "x = 1", "f(x)(x)", "'a'", "True", "1j", "x // 2", "inf", "1e999", "exp(x=x)",
    "x\0", "(" * 5000, "+".join(["x"] * 16), None, 3, "~x", "[x]", "x < 1",
])
def test_parse_refuses_everything_else_and_runs_nothing(text):
    with pytest.raises(ValueError):
        parse(text)


def test_search_split_holds_train_and_holdout_but_not_validation(data):
    s = search_split(data)
    assert sorted(s.x) == sorted([*data.train.x, *data.holdout.x])
    assert not set(s.x) & set(data.validation.x) and (np.diff(s.x) >= 0).all()


class FakePySR:
    """Takes the options of PySRRegressor that the adapter uses."""

    equations = ["1.0", "exp(x)", "((2.0 * exp(-0.5 * x)) + (0.3 * x))", "nan", "sin(x)"]
    made = []

    def __init__(self, **options):
        self.options, self.fits = options, []
        FakePySR.made.append(self)

    def fit(self, X, y, variable_names):
        self.fits.append((X, y, variable_names))
        self.equations_ = {"equation": self.equations}


@pytest.fixture
def fake_pysr(monkeypatch):
    monkeypatch.setattr(baselines, "_regressor", lambda: FakePySR)
    monkeypatch.setattr(baselines, "_warm", False)
    FakePySR.made = []
    return FakePySR


def test_pysr_with_equal_evaluations(fake_pysr, data):
    found = pysr(data, seed=7, evaluations=1234)
    warm, real = fake_pysr.made
    assert real.options["max_evals"] == 1234 and "timeout_in_seconds" not in real.options
    assert real.options["random_state"] == 7 and real.options["deterministic"] is True
    assert real.options["parallelism"] == "serial" and real.options["maxsize"] == 30
    assert set(real.options["binary_operators"]) == {"+", "-", "*", "/", "^"}
    assert set(real.options["unary_operators"]) == {"exp", "log"}
    (x, y, names), = real.fits
    assert x.shape == (len(search_split(data).x), 1) and names == ["x"]
    assert np.array_equal(x[:, 0], search_split(data).x)
    assert found.best is not None and found.seconds >= 0
    pysr(data, seed=8, evaluations=1234)
    assert len(fake_pysr.made) == 3  # only the first search of a process warms up


def test_pysr_with_equal_time(fake_pysr, data):
    pysr(data, seed=7, seconds=12.5)
    options = fake_pysr.made[-1].options
    assert options["timeout_in_seconds"] == 12.5 and "max_evals" not in options
    with pytest.raises(ValueError):
        pysr(data, seed=7)
    with pytest.raises(ValueError):
        pysr(data, seed=7, seconds=1, evaluations=1)


def test_the_final_formula_is_refitted_and_chosen_on_validation(fake_pysr, data):
    best = pysr(data, seed=7, evaluations=10).best
    assert skeleton(best.expr) == "((C * exp((C * x))) + (C * x))"
    assert is_recovered(best.expr, LAW, data.test)


def test_pysr_without_a_usable_formula(fake_pysr, data, monkeypatch):
    monkeypatch.setattr(fake_pysr, "equations", ["nan"])
    assert pysr(data, seed=7, evaluations=10).best is None


class Scripted:
    def __init__(self, *answers):
        self.answers, self.asked = answers, []

    def __call__(self, request, repeat):
        self.asked.append((request, repeat))
        return self.answers[(len(self.asked) - 1) % len(self.answers)]


def test_llmsr_finds_a_proposed_law(data):
    ask = Scripted("C * x", "sin(x)", None, "C * exp(C * x) + C * x")
    found = llmsr(data, 5_000, answers=8, seed=1, ask=ask)
    assert is_recovered(found.best.expr, LAW, data.test)
    assert len(ask.asked) == 8 and 0 < found.evaluations <= 5_000
    for request, _ in ask.asked:
        assert 1 <= len(request.formulas) <= 2
        assert all("C" in f or "x" in f for f in request.formulas)
        assert not any(ch.isdigit() for f in request.formulas for ch in f)
    assert len({r for _, r in ask.asked}) == 8  # each answer is drawn anew
    assert all(1000 * r + 1 < 2**32 for _, r in ask.asked)


def test_llmsr_asks_four_times_per_prompt(data):
    ask = Scripted("C * exp(C * x) + C * x", "x", "C", "C * x")
    llmsr(data, 100_000, answers=40, seed=3, ask=ask)
    prompts = [r.formulas for r, _ in ask.asked]
    assert all(len(set(prompts[i:i + 4])) == 1 for i in range(0, 40, 4))
    assert len(set(prompts)) > 1


def test_an_island_shows_better_formulas_last_and_prefers_them():
    island = baselines._Island()
    for score, text in ((-0.12, "b"), (-0.10, "a"), (-0.10, "a" * 90), (-9.0, "z")):
        island.add(score, text)
    rng = np.random.default_rng(1)
    shown = [island.sample(rng) for _ in range(500)]
    assert {p for p in shown if set(p) == {"a", "b"}} == {("b", "a")}
    flat = [t for p in shown for t in p]
    assert flat.count("a") > flat.count("a" * 90) > 0
    assert flat.count("a") + flat.count("a" * 90) > flat.count("b")
    assert "z" not in flat


def test_llmsr_is_repeatable_and_stops_with_the_budget(data):
    def run(budget=300):
        ask = Scripted("C * x", "C * x ** C + C", "exp(C * x)")
        return llmsr(data, budget, answers=50, seed=5, ask=ask), ask.asked

    (a, asked_a), (b, asked_b) = run(), run()
    assert a.best == b.best and asked_a == asked_b
    assert a.evaluations == 300 and len(asked_a) < 50


def test_formula_question_and_answers(server, tmp_path, monkeypatch):
    monkeypatch.setattr("physlaw.llm._pause", lambda s: None)
    advisor = FormulaAdvisor(FormulaConfig("sha", "b1", 0), tmp_path / "r", 1.0,
                             LocalClient(server.url, 10))
    server.replies = [server.answer(text=t) for t in (
        json.dumps({"formula": "C * x"}), "no", json.dumps({"formula": 3}), "no",
        json.dumps({"formula": "log(x)"}))]
    r = baselines.FormulaRequest(("x", "(C * x)"))
    assert advisor.ask(r, 5) == "C * x" and advisor.ask(r, 5) == "C * x"
    assert len(server.sent) == 1 and advisor.tokens(r, 5) == (1000, 300)
    assert advisor.ask(r, 6) is None and advisor.tokens(r, 6) == (2000, 600)
    assert advisor.ask(r, 7) == "log(x)" and advisor.tokens(r, 8) == (0, 0)
    text = server.sent[0][1]["messages"][1]["content"]
    assert "f_v0(x) = x\n" in text and "f_v1(x) = (C * x)\n" in text and "f_v2" in text
    server.replies = ["hang up"]
    with pytest.raises(ServerError):
        advisor.ask(r, 9)


def test_long_pysr_formulas_are_kept_and_refused_ones_counted(fake_pysr, data, monkeypatch):
    long = " + ".join(f"({c + 0.12345678901234567!r} * x)" for c in range(7))
    long = long.replace("* x", "* " + " " * 60 + "x")
    assert len(long) > 400
    monkeypatch.setattr(fake_pysr, "equations", [long, "nan", "sin(x)"])
    found = pysr(data, seed=7, evaluations=10)
    assert found.best is not None and found.refused == 2


def test_llmsr_counts_refused_answers(data):
    found = llmsr(data, 5_000, answers=8, seed=1, ask=Scripted("C * x", "sin(x)", None, "x"))
    assert found.refused == 4
