import json
import pickle
import re
import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from types import SimpleNamespace

import numpy as np
import pytest

from physlaw.advice import Evidence, Residuals
from physlaw.families import FAMILIES
from physlaw.llm import (
    CLIENT_OPTIONS,
    SCHEMA,
    SYSTEM,
    Advisor,
    CapReached,
    LLMConfig,
    accuracy,
    question,
)

CONFIG = LLMConfig()
GOOD = {f: {"reason": "r", "advice": a} for f, a in zip(FAMILIES, (1, 0.5, 0, -0.5, -1))}
ADVICE = [1, 0.5, 0, -0.5, -1]


def evidence(n=0) -> Evidence:
    return Evidence(
        tuple(Residuals(f, (0.1,) * 12, 0.3, n) for f in FAMILIES),
        {"direction": 1, "misfit_x": None, "misfit_log_x": 0.2, "slope_log_x": -1.0,
         "curvature_spread": 0.5},
    )


def reply(body=GOOD, stop="end_turn", tokens=(1_000, 500)):
    text = body if isinstance(body, str) else json.dumps(body)
    return SimpleNamespace(
        id="msg_1",
        model="claude-opus-5-6",
        stop_reason=stop,
        content=[SimpleNamespace(type="thinking", thinking=""), SimpleNamespace(type="text", text=text)],
        usage=SimpleNamespace(input_tokens=tokens[0], output_tokens=tokens[1]),
    )


class Fake:
    """Stands in for anthropic.Anthropic(). Gives the replies in order, then the last again."""

    def __init__(self, *replies, delay=0.0):
        self.replies = list(replies) or [reply()]
        self.sent = []
        self.delay = delay
        self.messages = self

    def create(self, **request):
        self.sent.append(request)
        time.sleep(self.delay)
        r = self.replies.pop(0) if len(self.replies) > 1 else self.replies[0]
        if isinstance(r, Exception):
            raise r
        return r


@pytest.fixture(autouse=True)
def waits(monkeypatch):
    """Retries wait in real runs, not in tests."""
    seen = []
    monkeypatch.setattr("physlaw.llm._pause", seen.append)
    return seen


class Offline(Exception):
    """A connection error: nobody knows whether the call was billed."""


class Overloaded(Exception):
    status_code = 529


def rows(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def advisor(tmp_path, client, cap=100.0, config=CONFIG):
    return Advisor(config, tmp_path / "record.jsonl", cap, client)


def test_valid_answer(tmp_path):
    a = advisor(tmp_path, Fake())
    np.testing.assert_array_equal(a(evidence()), ADVICE)
    assert a.spent() == pytest.approx((1_000 * 4 + 500 * 20) / 1e6)
    assert a.failed() == 0


def test_request_is_the_fixed_one(tmp_path):
    f = Fake()
    advisor(tmp_path, f)(evidence())
    (r,) = f.sent
    assert r["model"] == "claude-opus-5-6" and r["max_tokens"] == 16_000
    assert r["output_config"] == {
        "effort": "medium", "format": {"type": "json_schema", "schema": SCHEMA}
    }
    assert r["system"] == SYSTEM
    assert r["messages"] == [{"role": "user", "content": question(evidence())}]
    assert set(r) == {"model", "max_tokens", "output_config", "system", "messages"}


def test_schema_asks_for_every_family_with_the_number_last():
    assert SCHEMA["required"] == list(SCHEMA["properties"]) == list(FAMILIES)
    for p in SCHEMA["properties"].values():
        assert list(p["properties"]) == p["required"] == ["reason", "advice"]
        assert p["additionalProperties"] is False


def test_question_holds_the_evidence_and_nothing_else():
    text = question(evidence())
    sent = json.loads(text[text.index("{"):])
    assert set(sent) == {"shape", "residuals"}
    assert set(sent["residuals"]) == set(FAMILIES)
    assert set(sent["residuals"]["power"]) == {"averages", "neighbor_correlation", "sign_changes"}
    for word in ("fitness", "score", "rank", "round", "seed", "evaluations"):
        assert not re.search(rf"\b{word}", (text + SYSTEM).lower())


def test_question_marks_what_is_missing():
    e = Evidence(tuple(Residuals(f, None, None, None) for f in FAMILIES), None)
    text = question(e)
    sent = json.loads(text[text.index("{"):])
    assert sent["shape"] is None and sent["residuals"]["power"] is None


def changed(**kw):
    return GOOD | {"power": {"reason": "r", "advice": 0.0} | kw}


BAD = {
    "not json": reply('{"exponential": '),
    "empty": reply(""),
    "a list": reply("[1, 2]"),
    "family missing": reply({k: v for k, v in GOOD.items() if k != "power"}),
    "family added": reply(GOOD | {"sine": GOOD["power"]}),
    "no advice": reply(GOOD | {"power": {"reason": "r"}}),
    "family is a number": reply(GOOD | {"power": 0.5}),
    "too large": reply(changed(advice=1.01)),
    "too small": reply(changed(advice=-3)),
    "nan": reply(json.dumps(changed(advice=float("nan")))),
    "text": reply(changed(advice="0.5")),
    "boolean": reply(changed(advice=True)),
    "refusal": reply(stop="refusal"),
    "cut off": reply(stop="max_tokens"),
    "schema failure": reply(stop="schema_enforcement_failed"),
    "no content": SimpleNamespace(**(vars(reply()) | {"content": []})),
}


@pytest.mark.parametrize("bad", BAD.values(), ids=BAD)
def test_bad_output_gets_one_retry_then_zeros(tmp_path, bad):
    f = Fake(bad)
    a = advisor(tmp_path, f)
    np.testing.assert_array_equal(a(evidence()), 0)
    assert len(f.sent) == 2 and a.failed() == 1
    np.testing.assert_array_equal(advisor(tmp_path, f)(evidence()), 0)  # also after a restart
    assert len(f.sent) == 2


def test_retry_can_succeed_and_both_are_paid(tmp_path):
    a = advisor(tmp_path, Fake(BAD["refusal"], reply()))
    np.testing.assert_array_equal(a(evidence()), ADVICE)
    assert a.failed() == 0 and a.spent() == pytest.approx(2 * 0.014)


def test_identical_request_is_sent_once(tmp_path):
    f = Fake()
    a = advisor(tmp_path, f)
    a(evidence()), a(evidence()), advisor(tmp_path, f)(evidence())
    assert len(f.sent) == 1
    a(evidence(1))
    assert len(f.sent) == 2


def test_a_repeat_is_a_separate_question(tmp_path):
    f = Fake()
    a = advisor(tmp_path, f)
    a(evidence()), a.ask(evidence(), repeat=1), a.ask(evidence(), repeat=1)
    assert len(f.sent) == 2 and f.sent[0] == f.sent[1]


def test_another_config_does_not_reuse_answers(tmp_path):
    f = Fake()
    advisor(tmp_path, f)(evidence())
    advisor(tmp_path, f, config=LLMConfig(effort="high"))(evidence())
    assert len(f.sent) == 2


class Denied(Exception):
    status_code = 401


@pytest.mark.parametrize("error", [Offline("x"), Denied("x")])
def test_errors_stop_the_run_and_it_can_resume(tmp_path, error):
    f = Fake(reply(), error, reply())
    a = advisor(tmp_path, f)
    a(evidence(0))
    with pytest.raises(type(error)):
        a(evidence(1))
    b = advisor(tmp_path, f)
    for n in (0, 1, 2):
        np.testing.assert_array_equal(b(evidence(n)), ADVICE)
    assert len(f.sent) == 4  # 0, the error, 1 again, 2
    assert b.failed() == 0


def test_unknown_cost_is_counted_in_full_and_a_refused_call_is_free(tmp_path):
    a = advisor(tmp_path, Fake(Offline("x")))
    with pytest.raises(Offline):
        a(evidence())
    assert a.spent() >= 16_000 * 20 / 1e6
    b = Advisor(CONFIG, tmp_path / "other.jsonl", 100.0, Fake(Overloaded("x")))
    with pytest.raises(Overloaded):
        b(evidence())
    assert b.spent() == 0


class CredentialsError(Exception):
    pass


NO_SIGN_IN = "Could not resolve authentication method. Expected one of api_key, ..."


@pytest.mark.parametrize("error", [TypeError(NO_SIGN_IN), CredentialsError("expired")])
def test_a_call_that_never_left_is_free(tmp_path, error):
    a = advisor(tmp_path, Fake(error))
    with pytest.raises(type(error)):
        a(evidence())
    assert a.spent() == 0


def test_a_missing_client_costs_nothing(tmp_path):
    a = advisor(tmp_path, None)
    with pytest.raises(AssertionError):
        a(evidence())
    assert a.spent() == 0


def test_resume_after_one_bad_answer_sends_only_the_retry(tmp_path):
    f = Fake(BAD["empty"], Offline("x"), reply())
    with pytest.raises(Offline):
        advisor(tmp_path, f)(evidence())
    np.testing.assert_array_equal(advisor(tmp_path, f)(evidence()), ADVICE)
    assert len(f.sent) == 3


def test_cap_stops_before_the_call_that_could_pass_it(tmp_path):
    f = Fake()
    with pytest.raises(CapReached):
        advisor(tmp_path, f, cap=0.1)(evidence())  # one call can cost 0.32
    assert not f.sent
    a = advisor(tmp_path, f, cap=0.36)
    a(evidence(0)), a(evidence(1))
    with pytest.raises(CapReached):
        a(evidence(2))
    assert len(f.sent) == 2
    a(evidence(0))  # recorded answers stay free


def test_cap_covers_earlier_runs_and_calls_in_flight(tmp_path):
    f = Fake(delay=0.3)
    a = advisor(tmp_path, f, cap=0.5)  # room for one call at a time

    def ask(n):
        try:
            a(evidence(n))
        except CapReached:
            return "cap"

    with ThreadPoolExecutor(4) as pool:
        assert list(pool.map(ask, range(4))).count("cap") == 3
    assert len(f.sent) == 1
    with pytest.raises(CapReached):
        advisor(tmp_path, f, cap=0.32)(evidence(9))


@pytest.mark.parametrize("cap", [0, -1, float("nan"), float("inf")])
def test_cap_must_be_a_positive_number(tmp_path, cap):
    with pytest.raises(ValueError):
        advisor(tmp_path, Fake(), cap=cap)


def test_threads_with_the_same_question_share_one_call(tmp_path):
    f = Fake(delay=0.2)
    a = advisor(tmp_path, f)
    with ThreadPoolExecutor(6) as pool:
        answers = list(pool.map(lambda _: a(evidence()), range(6)))
    assert len(f.sent) == 1 and all((x == ADVICE).all() for x in answers)


def _ask_many(path, numbers):
    f = Fake(delay=0.01)
    a = Advisor(CONFIG, path, 100.0, f)
    for n in numbers:
        a(evidence(n))
    return len(f.sent)


def test_two_processes_share_the_record(tmp_path):
    path = tmp_path / "record.jsonl"
    with ProcessPoolExecutor(2) as pool:
        sent = sum(pool.map(_ask_many, [path] * 2, [range(20), range(19, -1, -1)]))
    assert sent == 20
    assert sum(r["kind"] == "answer" for r in rows(path)) == 20


def test_a_line_cut_short_by_a_crash_is_not_trusted(tmp_path):
    f = Fake()
    a = advisor(tmp_path, f)
    a(evidence(0)), a(evidence(1))
    path = tmp_path / "record.jsonl"
    path.write_text(path.read_text()[:-40])
    b = advisor(tmp_path, f)
    b(evidence(0)), b(evidence(1)), b(evidence(2))
    assert len(f.sent) == 4
    c = advisor(tmp_path, f)
    c(evidence(2))
    assert len(f.sent) == 4


def test_record_holds_what_was_asked_and_answered(tmp_path):
    advisor(tmp_path, Fake())(evidence())
    start, answer = rows(tmp_path / "record.jsonl")
    assert start["kind"] == "start" and start["request"]["system"] == SYSTEM
    assert start["config"]["input_price"] == 4 and start["config"]["output_price"] == 20
    assert answer["stop_reason"] == "end_turn" and answer["model"] == "claude-opus-5-6"
    assert (answer["input_tokens"], answer["output_tokens"]) == (1_000, 500)
    assert json.loads(answer["text"]) == GOOD and answer["advice"] == ADVICE


def test_no_credential_reaches_the_record(tmp_path, monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-secret-1")

    class Leaky(Exception):
        status_code = 401

    for error in (Leaky("bad key sk-secret-1"), Offline("sk-secret-1")):
        f = Fake(error)
        f.api_key = "sk-secret-1"
        with pytest.raises(type(error)):
            advisor(tmp_path, f)(evidence())
    assert "secret" not in (tmp_path / "record.jsonl").read_text()


def test_advisor_can_be_sent_to_another_process(tmp_path):
    a = pickle.loads(pickle.dumps(Advisor(CONFIG, tmp_path / "r", 1.0)))
    with pytest.raises(AssertionError, match="real API"):
        a(evidence())


def test_accuracy_splits_ties():
    assert accuracy([1, 0, 0, 0, 0], 0) == 1 and accuracy([1, 0, 0, 0, 0], 1) == 0
    assert accuracy([1, 1, 0, 0, 0], 1) == 0.5
    assert accuracy([0, 0, 0, 0, 0], 3) == pytest.approx(0.2)


def test_the_real_package_accepts_the_request_offline(tmp_path):
    """The official client with a fake transport: no network, no account."""
    anthropic = pytest.importorskip("anthropic")
    httpx2 = pytest.importorskip("httpx2")

    seen = []

    def handle(request):
        seen.append((dict(request.headers), json.loads(request.content)))
        body = {
            "id": "msg_1", "type": "message", "role": "assistant", "model": "claude-opus-5-6",
            "content": [{"type": "text", "text": json.dumps(GOOD)}], "stop_reason": "end_turn",
            "stop_sequence": None, "usage": {"input_tokens": 900, "output_tokens": 700},
        }
        return httpx2.Response(200, json=body)

    client = anthropic.Anthropic(
        api_key="not-a-key",
        base_url="http://offline.test",
        http_client=httpx2.Client(transport=httpx2.MockTransport(handle)),
    )
    a = advisor(tmp_path, client)
    np.testing.assert_array_equal(a(evidence()), ADVICE)
    assert a.spent() == pytest.approx((900 * 4 + 700 * 20) / 1e6)
    (headers, body), = seen
    assert body["output_config"]["format"]["schema"] == SCHEMA
    assert "temperature" not in body and "fallbacks" not in body
    assert "not-a-key" not in (tmp_path / "record.jsonl").read_text()


def test_the_real_package_reports_status_errors_offline(tmp_path):
    anthropic = pytest.importorskip("anthropic")
    httpx2 = pytest.importorskip("httpx2")

    client = anthropic.Anthropic(
        api_key="not-a-key",
        base_url="http://offline.test",
        max_retries=0,
        http_client=httpx2.Client(
            transport=httpx2.MockTransport(lambda r: httpx2.Response(429, json={}))
        ),
    )
    a = advisor(tmp_path, client)
    with pytest.raises(anthropic.RateLimitError):
        a(evidence())
    assert a.spent() == 0


def test_busy_answers_are_retried_and_each_try_is_recorded(tmp_path, waits):
    a = advisor(tmp_path, Fake(Overloaded("x"), Overloaded("x"), reply()))
    np.testing.assert_array_equal(a(evidence()), ADVICE)
    assert [r["kind"] for r in rows(tmp_path / "record.jsonl")] == [
        "start", "error", "start", "error", "start", "answer"
    ]
    assert a.spent() == pytest.approx(0.014) and waits == [2, 4]


def test_a_service_that_stays_busy_stops_the_run(tmp_path, waits):
    f = Fake(Overloaded("x"))
    with pytest.raises(Overloaded):
        advisor(tmp_path, f)(evidence())
    assert len(f.sent) == 5 and waits == [2, 4, 8, 16]


def test_a_lost_connection_is_not_retried(tmp_path):
    f = Fake(Offline("x"))
    with pytest.raises(Offline):
        advisor(tmp_path, f)(evidence())
    assert len(f.sent) == 1


def test_another_type_error_is_not_a_missing_sign_in(tmp_path):
    a = advisor(tmp_path, Fake(TypeError("something else")))
    with pytest.raises(TypeError):
        a(evidence())
    assert a.spent() > 0.3


@pytest.mark.parametrize("missing", ["content", "usage"])
def test_a_malformed_reply_is_a_bad_answer_at_full_cost(tmp_path, missing):
    f = Fake(SimpleNamespace(**(vars(reply()) | {missing: None, "stop_reason": None})))
    a = advisor(tmp_path, f)
    np.testing.assert_array_equal(a(evidence()), 0)
    assert len(f.sent) == 2 and a.failed() == 1
    if missing == "usage":
        assert a.spent() > 0.6


def real_client(handle):
    """The official client as the project builds it, on a transport that has no network."""
    anthropic = pytest.importorskip("anthropic")
    httpx2 = pytest.importorskip("httpx2")

    return anthropic.Anthropic(
        api_key="not-a-key",
        base_url="http://offline.test",
        http_client=httpx2.Client(transport=httpx2.MockTransport(handle)),
        **CLIENT_OPTIONS,
    )


def test_the_real_package_never_sends_more_than_is_reserved(tmp_path):
    httpx2 = pytest.importorskip("httpx2")

    sent = []

    def handle(request):
        sent.append(1)
        raise httpx2.ReadTimeout("too slow", request=request)

    a = advisor(tmp_path, real_client(handle))
    with pytest.raises(Exception, match="timed out"):
        a(evidence())
    assert len(sent) == 1 and a.spent() > 0.3


def test_no_network_at_all_is_free_and_stops(tmp_path):
    httpx2 = pytest.importorskip("httpx2")

    def handle(request):
        raise httpx2.ConnectError("no route", request=request)

    a = advisor(tmp_path, real_client(handle))
    with pytest.raises(Exception, match="no route"):
        a(evidence())
    assert a.spent() == 0
    assert sum(r["kind"] == "start" for r in rows(tmp_path / "record.jsonl")) == 5


def test_the_question_describes_the_code():
    from physlaw.advice import AVERAGES
    from physlaw.tasks import N_TRAIN

    text = question(evidence())
    assert f"at {N_TRAIN} points" in text and f"{AVERAGES} averages" in text


def test_paid_questions_keep_their_key(tmp_path):
    """The key was fixed before the client learned to talk to a local model."""
    advisor(tmp_path, Fake())(evidence())
    key = rows(tmp_path / "record.jsonl")[0]["key"]
    assert key == "b1ba4e7c4ede793012781bc28e6aed942b8d6cc636f081cd331edde3e74ac8d0"
