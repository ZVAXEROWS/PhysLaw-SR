import pytest


@pytest.fixture(autouse=True)
def no_real_calls(monkeypatch):
    """A test that would reach the real API fails instead."""

    def refuse():
        raise AssertionError("a test tried to use the real API")

    monkeypatch.setattr("physlaw.llm._real_client", refuse)
