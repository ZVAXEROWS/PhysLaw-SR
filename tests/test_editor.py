import json
from dataclasses import replace

import numpy as np
import pytest

from physlaw import editor
from physlaw.advice import Evidence, Residuals
from physlaw.editor import (
    MAX_INSERTED,
    BadEdit,
    Edit,
    EditAdvisor,
    EditConfig,
    EditRequest,
    apply,
    menu,
    random_editor,
)
from physlaw.expr import X, const, node, skeleton, to_text
from physlaw.families import FAMILIES
from physlaw.local import LocalClient, ServerError
from physlaw.portfolio import Portfolio
from physlaw.tasks import BALANCED_DEV, LAWS, make_data

# 0 add, 1 exp, 2 mul, 3 const, 4 x, 5 const
E = node("add", node("exp", node("mul", const(-0.6), X)), const(2.0))


@pytest.mark.parametrize("edit, expected, added", [
    (Edit("replace", 0, "mul"), "(exp((C * x)) * C)", 1),
    (Edit("replace", 1, "log"), "(log((C * x)) + C)", 1),
    (Edit("wrap", 4, "log(N)"), "(exp((C * log(x))) + C)", 1),
    (Edit("wrap", 1, "C / N"), "((C / exp((C * x))) + C)", 2),
    (Edit("wrap", 0, "N / x"), "((exp((C * x)) + C) / x)", 2),
    (Edit("delete", 5), "exp((C * x))", 0),
    (Edit("delete", 1), "C", 0),
    (Edit("insert", 1, "N + x ** C"), "((exp((C * x)) + (x ** C)) + C)", 4),
    (Edit("insert", 5, "N * log(x)"), "(exp((C * x)) + (C * log(x)))", 3),
])
def test_edits(edit, expected, added):
    result, count = apply(E, edit)
    assert skeleton(result) == expected and count == added
    assert result.size == E.size + added - (1 if edit.kind == "replace" else 0) \
        or edit.kind == "delete"


@pytest.mark.parametrize("edit", [
    Edit("replace", 0, "exp"), Edit("replace", 0, "add"), Edit("replace", 4, "mul"),
    Edit("replace", 0, "sin"), Edit("wrap", 6, "log(N)"), Edit("wrap", -1, "log(N)"),
    Edit("wrap", 1, "x"), Edit("delete", 0), Edit("delete", 2), Edit("insert", 1, "log(N)"),
    Edit("rewrite", 0, "3 * exp(x)"), Edit("delete", 1, "log(N)"),
])
def test_impossible_edits_are_refused(edit):
    with pytest.raises(BadEdit):
        apply(E, edit)


def test_no_edit_and_no_lineage_can_add_a_whole_law():
    assert MAX_INSERTED < min(law.expr.size for law in LAWS.values())
    for e in menu(E, MAX_INSERTED):
        assert apply(E, e)[1] <= MAX_INSERTED


def test_menu_holds_exactly_the_edits_that_work():
    full = menu(E, MAX_INSERTED)
    assert len(full) == len(set(full)) and {e.kind for e in full} == set(editor.KINDS)
    tried = [Edit(k, i, c) for k in editor.KINDS for i in range(-1, 8) for c in editor.CHOICES]

    def works(e):
        try:
            return apply(E, e)[1] <= MAX_INSERTED
        except BadEdit:
            return False

    assert set(full) == {e for e in tried if works(e)}
    assert {apply(E, e)[1] for e in menu(E, 1)} == {0, 1}
    assert {e.kind for e in menu(E, 0)} == {"delete"} and menu(X, 0) == []


def big(size):
    e = X
    while e.size < size - 1:
        e = node("add", e, X)
    return e if e.size == size else node("exp", e)


def test_menu_respects_the_size_limit():
    assert all(apply(big(29), e)[0].size <= 30 for e in menu(big(29), 4))
    assert {e.kind for e in menu(big(30), 4)} == {"replace", "delete"}


def request(e=E, room=MAX_INSERTED):
    residuals = tuple(Residuals(f, (0.1,) * 12, 0.3, 5) for f in FAMILIES)
    return EditRequest(Evidence(residuals, None), (e, None, E, X, E), (room,) * 5)


def test_random_editor_uses_the_menu_only():
    choose = random_editor(np.random.default_rng(1))
    kinds = set()
    for _ in range(100):
        edits = choose(request(room=2))
        assert edits[1] is None and edits[0] in menu(E, 2) and edits[3] in menu(X, 2)
        kinds.add(edits[0].kind)
    assert kinds == {"replace", "wrap", "delete"}
    assert random_editor(np.random.default_rng(1))(request(X, 0))[0] is None


def test_question_shows_skeletons_and_no_constants_or_fitness():
    text = editor.edit_question(request(room=3))
    asked = json.loads(text[text.index("{"):])
    formula = asked["formulas"]["exponential"]
    assert formula["formula"] == "(exp((C * x)) + C)" and formula["may_add"] == 3
    assert formula["nodes"][:2] == ["0: (exp((C * x)) + C)", "1: exp((C * x))"]
    assert len(formula["nodes"]) == 6 and asked["formulas"]["power"] is None
    assert "residuals" in asked and "0.6" not in text and "fitness" not in text


def answer(kind="wrap", number=0, choice="N * x", **others):
    one = {"reason": "r", "kind": kind, "node": number, "choice": choice}
    return json.dumps({f: others.get(f, one) for f in FAMILIES})


@pytest.fixture
def advisor(server, tmp_path, monkeypatch):
    monkeypatch.setattr("physlaw.llm._pause", lambda s: None)
    return lambda: EditAdvisor(EditConfig("sha", "b1", 0), tmp_path / "r", 1.0,
                               LocalClient(server.url, 10))


def test_model_edits(server, advisor):
    nothing = {"reason": "r", "kind": "none", "node": 0, "choice": ""}
    server.replies = [server.answer(text=answer(power=nothing))]
    a = advisor()
    assert a(request()) == [Edit("wrap", 0, "N * x"), None, *[Edit("wrap", 0, "N * x")] * 3]
    (_, body), = server.sent
    schema = body["response_format"]["json_schema"]["schema"]["properties"]["power"]["properties"]
    assert set(schema["kind"]["enum"]) == {*editor.KINDS, "none"}
    assert "advice" not in json.dumps(body) and "one JSON object" in body["messages"][1]["content"]
    assert advisor()(request()) == a(request()) and len(server.sent) == 1


@pytest.mark.parametrize("text", [
    "garbage", "{}", answer(kind="rewrite"), answer(number="0"), answer(number=True),
    answer(choice=3), answer(power=None),
])
def test_bad_answers_get_one_retry_then_no_edits(server, advisor, text):
    server.replies = [server.answer(text=text)]
    a = advisor()
    assert a(request()) == [None] * 5 and len(server.sent) == 2 and a.failed() == 1


def test_an_outage_is_not_a_missing_edit(server, advisor):
    server.replies = ["hang up"]
    with pytest.raises(ServerError):
        advisor()(request())


def portfolio(edit=None, budget=6_000, **kwargs):
    data = make_data(LAWS["log_square"], np.random.default_rng([1, 0]), 0.01)
    p = Portfolio(data, budget, 1, lambda f: np.full(5, 0.2), own_operators=True, edit=edit,
                  **kwargs)
    p.run()
    return p


def trace(p):
    return [r.__dict__ for r in p.log], [(s, to_text(i.expr)) for s, i in p.history]


def test_an_editor_that_does_nothing_changes_nothing():
    asked = []
    silent = portfolio(lambda r: asked.append(r) or [None] * 5)
    assert trace(silent) == trace(portfolio()) and len(asked) == 2
    assert portfolio().edits == [] and [e.outcome for e in silent.edits] == ["none"] * 10


def test_edits_are_judged_by_fitness_paid_for_and_logged():
    p = portfolio(random_editor(np.random.default_rng(5)))
    assert [e.round for e in p.edits] == [3] * 5 + [6] * 5
    assert {e.outcome for e in p.edits} <= {"entered", "too weak", "not valid", "none"}
    assert {e.outcome for e in p.edits} >= {"entered"}
    for e in p.edits:
        assert e.outcome == "none" or e.evaluations > 0
    assert p.counter.spent <= 6_000 and sum(q.spent for q in p.populations) == p.counter.spent
    json.dumps([e.__dict__ for e in p.edits], allow_nan=False)


def test_an_edit_that_does_not_fit_is_skipped():
    p = portfolio(lambda r: [Edit("wrap", 99, "log(N)")] * 5)
    assert {e.outcome for e in p.edits} == {"invalid"} and {e.evaluations for e in p.edits} == {0}
    assert trace(p) == trace(portfolio())


def test_the_lineage_cap_holds_through_the_whole_run():
    """An editor that always takes the largest edit the menu allows."""
    def greedy(r):
        for room in r.rooms:
            assert 0 <= room <= MAX_INSERTED
        return [max(menu(e, room), key=lambda m: apply(e, m)[1], default=None) if e else None
                for e, room in zip(r.formulas, r.rooms)]

    p = portfolio(greedy, 20_000, edit_at=tuple(range(2, 11)))
    edited = [i for q in p.populations for i in q.individuals if i.edited]
    assert edited  # children inherit the count
    for e in p.edits:
        assert e.added <= MAX_INSERTED


def test_a_child_carries_the_edits_of_both_parents_and_never_exceeds_the_cap():
    p = portfolio().populations[0]
    kinds = [frozenset(s) for s in ({(1, 2)}, {(2, 2)}, {(3, 3)})]
    p.individuals[:] = [replace(i, edits=kinds[n % 3]) for n, i in enumerate(p.individuals)]
    seen = set()
    for _ in range(600):
        p._breed()
        seen.add(p._child_edits)
    assert set(kinds) <= seen and kinds[0] | kinds[1] in seen
    assert max(sum(n for _, n in edits) for edits in seen) == MAX_INSERTED


def test_edits_after_the_budget_ends_are_logged():
    p = portfolio(random_editor(np.random.default_rng(5)), 700, edit_at=tuple(range(1, 11)))
    assert len(p.edits) == 50 and p.counter.spent == 700
    assert {(e.round, e.family) for e in p.edits} == {
        (r, f) for r in range(1, 11) for f in FAMILIES}
