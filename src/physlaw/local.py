"""Asks a free model that runs on this computer, through llama-server.

Nothing leaves this computer: any other address is refused, and proxies and redirects are not
followed. LocalConfig and LocalClient take the place of the paid ones in physlaw.llm.Advisor.
"""

import argparse
import hashlib
import json
import os
import time
from dataclasses import asdict, dataclass
from http.client import HTTPConnection, HTTPException
from pathlib import Path
from types import SimpleNamespace
from urllib.parse import urlsplit

from physlaw.advice import Evidence
from physlaw.llm import SCHEMA, SYSTEM, Advisor, question

MODEL = "models/Qwen3.5-4B-Q4_K_M.gguf"
MODEL_SHA256 = "217002fa8008ef4fc6d548353a3aebef055a96e6ff8e0e2c0953ef8254a89c14"
TIMEOUT = 1800  # seconds for one answer, with the wait for those before it

# The server does not show the schema to the model, so the format is explained here as well.
FORMAT = """\
Answer with one JSON object and nothing else. It has exactly these five keys:
exponential, power, logarithmic, polynomial, logistic. Each value is an object
with "reason" (one short sentence) and then "advice" (a number from -1 to 1)."""

LOAD_TRIES, LOAD_WAIT = 150, 2  # a server that is still loading gets five minutes

_pause = time.sleep


class ServerError(Exception):
    """The server gave no usable reply. This is not a bad answer of the model."""

    def __init__(self, message: str, status_code: int | None = None):
        super().__init__(message)
        self.status_code = status_code


class WrongServer(Exception):
    """The server does not run the planned model."""


@dataclass(frozen=True)
class LocalConfig:
    model_sha256: str
    server_build: str
    thinking: int = 2048  # most tokens of thinking, 0 for none
    enforce: bool = True  # the server forces the answer into the schema
    max_tokens: int = 4096  # includes the thinking

    def cost(self, input_tokens: int, output_tokens: int) -> float:
        return 0.0

    def most(self, request: dict) -> float:
        return 0.0

    def prompt(self, e: Evidence) -> tuple[str, str, str, dict]:
        """System text, question, and the name and schema of the answer."""
        return SYSTEM, f"{question(e)}\n\n{FORMAT}", "advice", SCHEMA

    def request(self, e: Evidence, repeat: int, attempt: int) -> dict:
        system, asked, name, schema = self.prompt(e)
        request = {
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": asked},
            ],
            "temperature": 0.6,
            "top_p": 0.95,
            "top_k": 20,
            "min_p": 0.0,
            "presence_penalty": 0.0,
            "seed": 1000 * repeat + attempt,
            "max_tokens": self.max_tokens,
            "reasoning_budget_tokens": self.thinking,
            "chat_template_kwargs": {"enable_thinking": self.thinking > 0},
            "reasoning_format": "deepseek",  # thinking comes back apart from the answer
        }
        if self.enforce:
            request["response_format"] = {
                "type": "json_schema", "json_schema": {"name": name, "schema": schema},
            }
        return request

    def identity(self, e: Evidence) -> object:
        return [asdict(self), self.request(e, 0, 0)]


class LocalClient:
    """Has the one method that Advisor uses: messages.create."""

    def __init__(self, url: str, timeout: float):
        self._address, self._timeout = _address(url), timeout
        self.messages = self

    def create(self, **request) -> SimpleNamespace:
        status, body = _call(self._address, "POST", "/v1/chat/completions", request, self._timeout)
        if status != 200:
            raise ServerError(f"the server answered with status {status}", status)
        try:
            choice, used = body["choices"][0], body["usage"]
            message, finish = choice["message"], choice["finish_reason"]
            return SimpleNamespace(
                id=body["id"],
                model=body["model"],
                stop_reason="end_turn" if finish == "stop" else finish,
                content=[
                    SimpleNamespace(type="thinking", thinking=message.get("reasoning_content") or ""),
                    SimpleNamespace(type="text", text=message.get("content") or ""),
                ],
                usage=SimpleNamespace(
                    input_tokens=used["prompt_tokens"], output_tokens=used["completion_tokens"]
                ),
            )
        except (KeyError, IndexError, TypeError, AttributeError) as err:
            raise ServerError("the reply does not look like one from llama-server") from err


def check_server(url: str, model: Path, sha256: str) -> str:
    """The server's build, once it is ready and proven to run this file with this SHA-256."""
    address = _address(url)
    if not Path(model).is_file():
        raise WrongServer(f"there is no file {model}")
    with open(model, "rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != sha256:
            raise WrongServer(f"the SHA-256 of {model} is not the planned one")
    try:
        for _ in range(LOAD_TRIES):
            status, _ = _call(address, "GET", "/health", None, 10)
            if status != 503:
                break
            _pause(LOAD_WAIT)
        else:
            raise WrongServer("the server is still loading")
        status, props = _call(address, "GET", "/props", None, 10)
    except ServerError as err:
        raise WrongServer(f"no answer from {url}: is llama-server running?") from err
    if status != 200 or not isinstance(props, dict):
        raise WrongServer("the server does not say which model it runs")
    try:
        same = os.path.samefile(props["model_path"], model)
    except (KeyError, TypeError, OSError):
        same = False
    if not same:
        raise WrongServer(f"the server runs another model: {props.get('model_path')}")
    return str(props.get("build_info"))


def add_options(parser: argparse.ArgumentParser) -> None:
    """The options that `connect` needs. The defaults are the setting chosen by the trial."""
    parser.add_argument("--server", default="http://127.0.0.1:8080", help="on this computer only")
    parser.add_argument("--model", default=MODEL, help="the file that the server runs")
    parser.add_argument("--thinking", type=int, default=0, help="most thinking tokens, 0: none")
    parser.add_argument("--record", help="every answer of the model; an existing one is resumed")


def connect(
    args: argparse.Namespace, config: type[LocalConfig] = LocalConfig,
    advisor: type[Advisor] = Advisor,
) -> Advisor:
    """An advisor that asks the planned model on this computer. ValueError for bad options."""
    if not args.record:
        raise ValueError("the model needs --record")
    if not 0 <= args.thinking < config.max_tokens:
        raise ValueError(f"--thinking must be from 0 to {config.max_tokens - 1}")
    client = LocalClient(args.server, TIMEOUT)
    build = check_server(args.server, Path(args.model), MODEL_SHA256)
    settings = config(MODEL_SHA256, build, args.thinking)
    return advisor(settings, Path(args.record), 1.0, client)  # the cap is unused: it is free


def _address(url: str) -> tuple[str, int]:
    parts = urlsplit(url)
    if parts.scheme != "http" or parts.hostname not in ("127.0.0.1", "localhost"):
        raise ValueError(f"{url!r} is not this computer; use http://127.0.0.1:PORT")
    return "127.0.0.1", parts.port or 80


def _call(
    address: tuple[str, int], method: str, path: str, body: dict | None, timeout: float
) -> tuple[int, object]:
    connection = HTTPConnection(*address, timeout=timeout)
    try:
        data = None if body is None else json.dumps(body, allow_nan=False)
        connection.request(method, path, data, {"Content-Type": "application/json"})
        reply = connection.getresponse()
        text = reply.read()
    except (OSError, HTTPException) as err:
        raise ServerError(f"no reply from the server: {type(err).__name__}") from err
    finally:
        connection.close()
    try:
        return reply.status, json.loads(text)
    except ValueError:
        return reply.status, None
