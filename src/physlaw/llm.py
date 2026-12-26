"""Asks one fixed model for advice, and keeps every answer in a file.

The model sees Evidence only. It never sees fitness and never writes a formula. An answer that is
in the file is never paid for again, and that file is what makes a run repeatable.
"""

import fcntl
import hashlib
import json
import math
import os
import time
import uuid
from collections import defaultdict
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import BinaryIO

import numpy as np

from physlaw.advice import Evidence
from physlaw.families import FAMILIES

TRIES = 2  # a bad answer gets one retry
WAITS = (2, 4, 8, 16)  # seconds before asking again when the service is busy
# The package would retry on its own, also after a lost connection that may have been billed, and
# the cap would not see it. All retries are made here instead, one record entry each.
CLIENT_OPTIONS = {"max_retries": 0}
SCHEMA_TOKENS = 2_000  # more than the instructions the API adds for the answer format

SYSTEM = """\
You advise a symbolic regression search. Five searches look for a formula
y = f(x), each built around one hypothesis: exponential, power, logarithmic,
polynomial, logistic. The true formula may combine a hypothesis with simple
terms such as a line or a square.

You get measurements of the data and, for each hypothesis, the shape of what
its best formula so far fails to explain. Residuals are divided by their own
spread, so their size says nothing about how good a formula is. Structure in
them means something is still missing. Residuals that look like noise mean
little is missing.

For each hypothesis, say whether it deserves more or less computing time.
Give advice from -1 (much less) to 1 (much more), and 0 when you cannot tell.
Judge which hypothesis can lead to the true formula, not only which one looks
best now. Do not propose a formula."""

FIELDS = """\
shape: measured on a smooth curve through the data. null means it could not be measured.
- direction: 1 always rising, -1 always falling, 0 both
- misfit_x: distance of ln|slope| from a straight line in x, near 0 for an exponential
- misfit_log_x: the same against ln x, near 0 for a power or a logarithm
- slope_log_x: slope of that line, -1 for a logarithm, p - 1 for x^p
- curvature_spread: how much the curvature varies, near 0 for a square

residuals: data minus the best formula of each hypothesis, at 60 points sorted by x. null means
that hypothesis has no valid formula yet.
- averages: 12 averages from low to high x, in units of the spread
- neighbor_correlation: near 0 for noise, near 1 for a smooth pattern
- sign_changes: about 30 for noise, few for a smooth pattern

"""

# One object per family: in a list, long text at the end of an item can end the list early.
_OPINION = {
    "type": "object",
    "properties": {
        "reason": {"type": "string", "description": "one short sentence"},
        "advice": {"type": "number", "description": "from -1 to 1"},
    },
    "required": ["reason", "advice"],
    "additionalProperties": False,
}
SCHEMA = {
    "type": "object",
    "properties": {family: _OPINION for family in FAMILIES},
    "required": list(FAMILIES),
    "additionalProperties": False,
}


class CapReached(Exception):
    """The next call could cost more than the spending cap allows."""


@dataclass(frozen=True)
class LLMConfig:
    model: str = "claude-opus-5-6"
    effort: str = "medium"
    max_tokens: int = 16_000  # includes the model's thinking
    input_price: float = 4.0  # dollars per million tokens
    output_price: float = 20.0

    def cost(self, input_tokens: int, output_tokens: int) -> float:
        return (input_tokens * self.input_price + output_tokens * self.output_price) / 1e6

    def most(self, request: dict) -> float:
        """The highest possible cost. A token is at least one character, so it is not too low."""
        length = len(request["system"]) + len(request["messages"][0]["content"])
        return self.cost(length + SCHEMA_TOKENS, self.max_tokens)

    def request(self, e: Evidence, repeat: int, attempt: int) -> dict:
        return {
            "model": self.model,
            "max_tokens": self.max_tokens,
            "output_config": {
                "effort": self.effort,
                "format": {"type": "json_schema", "schema": SCHEMA},
            },
            "system": SYSTEM,
            "messages": [{"role": "user", "content": question(e)}],
        }

    def identity(self, e: Evidence) -> object:
        """Whatever makes two questions the same question."""
        return self.request(e, 0, 0)


def evidence_values(e: Evidence) -> dict:
    residuals = {}
    for r in e.residuals:
        values = asdict(r)
        residuals[values.pop("family")] = None if r.averages is None else values
    return {"shape": e.shape, "residuals": residuals}


def question(e: Evidence) -> str:
    return FIELDS + json.dumps(evidence_values(e), allow_nan=False)


def accuracy(advice: Sequence[float], correct: int) -> float:
    """1 when the highest advice goes to the correct family. Ties are split."""
    top = [i for i, a in enumerate(advice) if a == max(advice)]
    return 1 / len(top) if correct in top else 0.0


def _real_client():
    import anthropic  # optional: uv sync --group llm

    # Takes the user's own sign-in from the environment. Never another model: no fallbacks.
    return anthropic.Anthropic(**CLIENT_OPTIONS)


_pause = time.sleep


def not_signed_in(err: Exception) -> bool:
    """The package found no usable sign-in, so nothing was sent."""
    missing = isinstance(err, TypeError) and "authentication method" in str(err)
    return missing or type(err).__name__ == "CredentialsError"


def _never_connected(err: Exception) -> bool:
    return type(err.__cause__).__name__ in ("ConnectError", "ConnectTimeout")


def _is_free(err: Exception) -> bool:
    """The API refused the call or never received it. After a lost connection nobody knows."""
    refused = isinstance(getattr(err, "status_code", None), int)
    return refused or not_signed_in(err) or _never_connected(err)


def _may_pass(err: Exception) -> bool:
    status = getattr(err, "status_code", None)
    busy = isinstance(status, int) and (status in (408, 409, 429) or status >= 500)
    return busy or _never_connected(err)


def _parsed(reply) -> tuple[str | None, object, str]:
    """What is wrong with a reply (None: nothing), the JSON value in it, and the text."""
    texts = [b.text for b in reply.content or [] if b.type == "text"]
    text = texts[-1] if texts else ""
    if reply.stop_reason != "end_turn":
        return f"stopped: {reply.stop_reason}", None, text
    try:
        return None, json.loads(text), text
    except (ValueError, RecursionError):
        return "not JSON", None, text


def by_family(answer: object) -> list[dict] | None:
    """The object of each family, in order. None when the families are wrong."""
    if not isinstance(answer, dict) or set(answer) != set(FAMILIES):
        return None
    return [v if isinstance(v, dict) else {} for v in map(answer.get, FAMILIES)]


class Advisor:
    """Callable as Portfolio's `advise`. Safe with several threads and processes on one record.

    An error from the API is not a bad answer: it stops the run, which can then be resumed.
    """

    def __init__(self, config: LLMConfig, record: Path, cap_usd: float, client=None):
        if not (math.isfinite(cap_usd) and cap_usd > 0):
            raise ValueError("the spending cap must be a number of dollars above 0")
        self.config = config
        self._record = Path(record)
        self._cap = cap_usd
        self._client = client
        self._offset = 0  # how far the record has been read
        self._answers: dict[str, list[list | None]] = defaultdict(list)
        self._tokens: dict[str, list[int]] = {}
        self._costs: dict[str, float] = {}  # per call; the maximum while its cost is unknown

    def __call__(self, e: Evidence) -> np.ndarray:
        return self.ask(e)

    def _check(self, answer: object) -> tuple[str | None, list | None]:
        """What is wrong with an answer (None: nothing), and what to keep of it."""
        opinions = by_family(answer)
        if opinions is None:
            return "wrong families", None
        advice = [o.get("advice") for o in opinions]
        if not all(type(a) in (int, float) and -1 <= a <= 1 for a in advice):
            return "advice is not a number from -1 to 1", None
        return None, advice

    def _result(self, advice: list | None) -> np.ndarray:
        """None: every try was a bad answer."""
        return np.zeros(len(FAMILIES)) if advice is None else np.array(advice, dtype=float)

    def ask(self, e: Evidence, repeat: int = 0) -> np.ndarray:
        """A repeat above 0 asks the same question again, to see how stable the answer is."""
        key = self._key(e, repeat)
        with self._only_one(key):
            while True:
                with self._open_record():
                    known = self._answers.get(key, [])
                    if known and known[-1] is not None:
                        return self._result(known[-1])
                if len(known) >= TRIES:
                    return self._result(None)
                self._send_when_free(key, repeat, self.config.request(e, repeat, len(known)))

    def tokens(self, e: Evidence, repeat: int = 0) -> tuple[int, int]:
        """Input and output tokens of every try at this question, also from an earlier run."""
        with self._open_record():
            return tuple(self._tokens.get(self._key(e, repeat), (0, 0)))

    def _key(self, e: Evidence, repeat: int) -> str:
        identity = json.dumps([self.config.identity(e), repeat], sort_keys=True)
        return hashlib.sha256(identity.encode()).hexdigest()

    def spent(self) -> float:
        """Dollars over the whole record. A call with an unknown cost counts at its maximum."""
        with self._open_record():
            return sum(self._costs.values())

    def failed(self) -> int:
        """Questions that ended without a result because every try was a bad answer."""
        with self._open_record():
            return sum(len(a) >= TRIES and a[-1] is None for a in self._answers.values())

    def _send_when_free(self, key: str, repeat: int, request: dict) -> None:
        for wait in WAITS:
            try:
                return self._send(key, repeat, request)
            except Exception as err:
                if not _may_pass(err):
                    raise
            _pause(wait)
        self._send(key, repeat, request)

    def _send(self, key: str, repeat: int, request: dict) -> None:
        if self._client is None:
            self._client = _real_client()
        call = uuid.uuid4().hex
        most = self.config.most(request)
        with self._open_record() as f:
            spent = sum(self._costs.values())
            if spent + most > self._cap:
                raise CapReached(
                    f"${spent:.2f} is spent or in flight, and one more call can cost "
                    f"${most:.2f}: the cap is ${self._cap:.2f}"
                )
            self._write(f, {
                "kind": "start", "call": call, "key": key, "repeat": repeat, "cost": most,
                "config": asdict(self.config), "request": request,
            })
        began = time.monotonic()
        try:
            reply = self._client.messages.create(**request)
        except Exception as err:
            # Otherwise the maximum stays counted. The message is left out of the record: it
            # could hold a key.
            if _is_free(err):
                with self._open_record() as f:
                    self._write(f, {
                        "kind": "error", "call": call, "cost": 0.0,
                        "error": type(err).__name__, "status": getattr(err, "status_code", None),
                    })
            raise
        seconds = time.monotonic() - began
        problem, answer, text = _parsed(reply)
        advice = None
        if problem is None:
            problem, advice = self._check(answer)
        used = reply.usage
        tokens = (used.input_tokens, used.output_tokens) if used else (None, None)
        with self._open_record() as f:
            self._write(f, {
                "kind": "answer", "call": call, "key": key,
                "cost": self.config.cost(*tokens) if used else most,
                "input_tokens": tokens[0], "output_tokens": tokens[1],
                "id": reply.id, "model": reply.model, "stop_reason": reply.stop_reason,
                "problem": problem, "advice": advice, "text": text,
                "thinking": "".join(b.thinking for b in reply.content or [] if b.type == "thinking"),
                "seconds": round(seconds, 3),
            })

    @contextmanager
    def _only_one(self, key: str) -> Iterator[None]:
        """Others with the same question wait here, then find the answer in the record."""
        folder = self._record.with_name(self._record.name + ".locks")
        folder.mkdir(parents=True, exist_ok=True)
        with open(folder / key[:2], "ab") as f:
            fcntl.flock(f, fcntl.LOCK_EX)
            yield

    @contextmanager
    def _open_record(self) -> Iterator[BinaryIO]:
        """Holds the record alone, with everything in it read. Also keeps threads apart."""
        with open(self._record, "a+b") as f:
            fcntl.flock(f, fcntl.LOCK_EX)
            f.seek(self._offset)
            new = f.read()
            if new and not new.endswith(b"\n"):  # a crash cut the last line short
                f.write(b"\n")
                f.flush()
                new += b"\n"
            self._offset += len(new)
            for line in new.splitlines():
                self._read(line)
            yield f

    def _read(self, line: bytes) -> None:
        try:
            row = json.loads(line)
        except ValueError:
            return  # cut short: its start still counts as a cost, and it is asked again
        self._costs[row["call"]] = row["cost"]
        if row["kind"] == "answer":
            self._answers[row["key"]].append(row["advice"])
            used = self._tokens.setdefault(row["key"], [0, 0])
            used[0] += row.get("input_tokens") or 0
            used[1] += row.get("output_tokens") or 0

    def _write(self, f: BinaryIO, row: dict) -> None:
        f.write(json.dumps(row, allow_nan=False).encode() + b"\n")
        f.flush()
        os.fsync(f.fileno())
