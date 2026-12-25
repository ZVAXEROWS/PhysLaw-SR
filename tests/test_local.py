import hashlib
import json

import numpy as np
import pytest

from physlaw.advice import Evidence, Residuals
from physlaw.families import FAMILIES
from physlaw.llm import SCHEMA, SYSTEM, Advisor, question
from physlaw.local import (
    FORMAT,
    LocalClient,
    LocalConfig,
    ServerError,
    WrongServer,
    check_server,
)

SHA = hashlib.sha256(b"weights").hexdigest()
CONFIG = LocalConfig(SHA, "b1")
ADVICE = [-1, 1, -1, -1, -1]


@pytest.fixture(autouse=True)
def waits(monkeypatch):
    seen = []
    monkeypatch.setattr("physlaw.llm._pause", seen.append)
    monkeypatch.setattr("physlaw.local._pause", seen.append)
    return seen


def evidence(n=0):
    return Evidence(tuple(Residuals(f, (0.1,) * 12, 0.3, n) for f in FAMILIES), None)


def advisor(server, tmp_path, config=CONFIG):
    return Advisor(config, tmp_path / "record.jsonl", 1.0, LocalClient(server.url, 10))


def rows(tmp_path):
    return [json.loads(line) for line in (tmp_path / "record.jsonl").read_text().splitlines()]


def test_local_request(server, tmp_path):
    np.testing.assert_array_equal(advisor(server, tmp_path)(evidence()), ADVICE)
    ((path, body),) = server.sent
    assert path == "/v1/chat/completions"
    system, user = body.pop("messages")
    assert system == {"role": "system", "content": SYSTEM}
    assert user == {"role": "user", "content": question(evidence()) + "\n\n" + FORMAT}
    assert body == {
        "temperature": 0.6, "top_p": 0.95, "top_k": 20, "min_p": 0, "presence_penalty": 0,
        "seed": 0, "max_tokens": 4096, "reasoning_budget_tokens": 2048,
        "chat_template_kwargs": {"enable_thinking": True}, "reasoning_format": "deepseek",
        "response_format": {"type": "json_schema", "json_schema": {"name": "advice", "schema": SCHEMA}},
    }


def test_the_other_trial_settings(server, tmp_path):
    advisor(server, tmp_path, LocalConfig(SHA, "b1", enforce=False))(evidence())
    advisor(server, tmp_path, LocalConfig(SHA, "b1", thinking=0))(evidence())
    free, quick = (body for _, body in server.sent)
    assert "response_format" not in free and free["reasoning_budget_tokens"] == 2048
    assert quick["chat_template_kwargs"] == {"enable_thinking": False}
    assert quick["reasoning_budget_tokens"] == 0 and "response_format" in quick


def test_the_format_text_names_every_family_and_no_example_value():
    assert all(f in FORMAT for f in FAMILIES) and FORMAT.count("advice") == 1
    assert "{" not in FORMAT


def test_retry_and_repeat_use_other_seeds(server, tmp_path):
    server.replies = [server.answer(text="garbage")]
    a = advisor(server, tmp_path)
    np.testing.assert_array_equal(a(evidence()), 0)
    a.ask(evidence(), repeat=1)
    assert [body["seed"] for _, body in server.sent] == [0, 1, 1000, 1001] and a.failed() == 2


def test_another_model_build_or_setting_is_another_question(server, tmp_path):
    configs = (CONFIG, LocalConfig("other", "b1"), LocalConfig(SHA, "b2"),
               LocalConfig(SHA, "b1", thinking=0), LocalConfig(SHA, "b1", enforce=False))
    for c in configs * 2:
        advisor(server, tmp_path, c)(evidence())
    assert len(server.sent) == 5


@pytest.mark.parametrize("finish", ["length", "tool_calls", None])
def test_finish_reasons(server, tmp_path, finish):
    server.replies = [server.answer(finish=finish), server.answer()]
    np.testing.assert_array_equal(advisor(server, tmp_path)(evidence()), ADVICE)
    assert len(server.sent) == 2


def test_thinking_is_not_part_of_the_answer(server, tmp_path):
    server.replies = [server.answer(thinking="maybe {}")]
    np.testing.assert_array_equal(advisor(server, tmp_path)(evidence()), ADVICE)
    answer = rows(tmp_path)[1]
    assert answer["thinking"] == "maybe {}" and "maybe" not in answer["text"]
    assert answer["seconds"] >= 0


@pytest.mark.parametrize("text", ["<think>a</think>{}", "", None])
def test_thinking_or_nothing_in_the_answer_is_a_bad_answer(server, tmp_path, text):
    reply = server.answer()
    reply["choices"][0]["message"]["content"] = text
    del reply["choices"][0]["message"]["reasoning_content"]
    server.replies = [reply]
    a = advisor(server, tmp_path)
    np.testing.assert_array_equal(a(evidence()), 0)
    assert a.failed() == 1


@pytest.mark.parametrize("url", ["http://127.0.0.1:8080", "http://localhost:1"])
def test_this_computer_is_accepted(url):
    LocalClient(url, 1)


@pytest.mark.parametrize("url", [
    "http://example.com", "https://api.anthropic.com", "http://127.0.0.1@example.com:80",
    "http://127.0.0.1.example.com", "http://0.0.0.0:80", "http://192.168.1.2:8080", "127.0.0.1:80",
    "file:///etc/passwd", "",
])
def test_only_this_computer(url, tmp_path):
    with pytest.raises(ValueError, match="this computer"):
        LocalClient(url, 1)
    with pytest.raises(ValueError, match="this computer"):
        check_server(url, tmp_path / "m", SHA)


def test_proxies_and_redirects_cannot_send_it_elsewhere(server, tmp_path, monkeypatch):
    monkeypatch.setenv("http_proxy", "http://127.0.0.1:9")
    monkeypatch.setenv("no_proxy", "")
    advisor(server, tmp_path)(evidence())
    assert len(server.sent) == 1
    server.replies = [307]
    with pytest.raises(ServerError):
        advisor(server, tmp_path)(evidence(1))
    assert len(server.sent) == 2


def test_check_server_returns_the_build(server):
    assert check_server(server.url, server.model_path, SHA) == "b11429-test"


def test_wrong_model_is_refused(server, tmp_path):
    with pytest.raises(WrongServer, match="SHA-256"):
        check_server(server.url, server.model_path, "0" * 64)
    twin = tmp_path / "twin.gguf"
    twin.write_bytes(b"weights")
    with pytest.raises(WrongServer, match="another model"):
        check_server(server.url, twin, SHA)
    server.model_path = "gone.gguf"
    with pytest.raises(WrongServer, match="another model"):
        check_server(server.url, twin, SHA)


def test_a_missing_model_file_is_explained(server, tmp_path):
    with pytest.raises(WrongServer, match="no file"):
        check_server(server.url, tmp_path / "none.gguf", SHA)


def test_server_that_is_loading_is_waited_for(server, waits):
    server.loading = 3
    assert check_server(server.url, server.model_path, SHA)
    assert len(waits) == 3


def test_no_server_is_explained(server):
    server.stop()
    with pytest.raises(WrongServer, match="no answer"):
        check_server(server.url, server.model_path, SHA)


def test_a_busy_server_is_asked_again(server, tmp_path, waits):
    server.replies = [503, 503, server.answer()]
    a = advisor(server, tmp_path)
    np.testing.assert_array_equal(a(evidence()), ADVICE)
    assert waits == [2, 4] and a.failed() == 0


@pytest.mark.parametrize("trouble", ["hang up", 400, 500])
def test_server_that_stops_ends_the_run_and_it_resumes(server, tmp_path, trouble):
    a = advisor(server, tmp_path)
    a(evidence(0))
    server.replies = [trouble]
    with pytest.raises(ServerError):
        a(evidence(1))
    assert a.failed() == 0
    server.replies, before = [server.answer()], len(server.sent)
    b = advisor(server, tmp_path)
    for n in (0, 1):
        np.testing.assert_array_equal(b(evidence(n)), ADVICE)
    assert len(server.sent) == before + 1


def test_a_reply_that_is_not_from_llama_server_stops_the_run(server, tmp_path):
    server.replies = [{"hello": 1}]
    with pytest.raises(ServerError):
        advisor(server, tmp_path)(evidence())


def test_answers_cost_nothing(server, tmp_path):
    a = advisor(server, tmp_path)
    a(evidence())
    server.replies = ["hang up"]
    with pytest.raises(ServerError):
        a(evidence(1))
    assert a.spent() == 0
