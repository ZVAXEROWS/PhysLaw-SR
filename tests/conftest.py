import hashlib
import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np
import pytest
from scipy.optimize import least_squares

from physlaw.families import FAMILIES


@pytest.fixture(autouse=True)
def no_real_calls(monkeypatch):
    """A test that would reach the real API fails instead."""

    def refuse():
        raise AssertionError("a test tried to use the real API")

    monkeypatch.setattr("physlaw.llm._real_client", refuse)


def arithmetic() -> str:
    """A fingerprint of how this computer rounds. It uses no code of the project."""
    x = np.linspace(0.1, 5, 200)
    values = [np.exp(-x), np.log(x), x**1.7, x**-0.3, np.exp(x) / (1 + np.exp(x))]
    for f, start in (
        (lambda c: c[0] * np.exp(c[1] * x) + c[2] - np.log(x), [1.0, -0.5, 0.3]),
        (lambda c: c[0] * x ** c[1] + c[2] * x - np.sqrt(x + 1), [1.0, 0.7, 0.1]),
        (lambda c: c[0] / (1 + c[1] * np.exp(c[2] * x)) - np.tanh(x), [1.0, 2.0, -1.0]),
    ):
        for method in ("lm", "trf"):
            values.append(least_squares(f, start, method=method, max_nfev=30).x)
    a = np.vander(x, 6)
    values += [a.T @ a, np.linalg.lstsq(a, np.sin(x), rcond=None)[0]]
    return hashlib.sha256(b"".join(v.tobytes() for v in values)).hexdigest()[:16]


@pytest.fixture(scope="session")
def same_rounding():
    """For tests that compare a whole search bit for bit with a recorded one.

    Processors round the last digit differently, and one digit can send a search down another path.
    So the comparison only means something where the arithmetic is that of the recording.
    """
    if arithmetic() != "bdc1bbf11b9bbdc3":
        pytest.skip("this processor rounds differently from the one that recorded the run")


class FakeServer:
    """Looks like llama-server to a client. `replies` are used in order, the last one forever."""

    def __init__(self, model_path):
        self.model_path, self.build = str(model_path), "b11429-test"
        self.sent, self.loading, self.active, self.most_active = [], 0, 0, 0
        self.replies = [self.answer()]
        fake = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def give(self, status, body):
                data = json.dumps(body).encode()
                self.send_response(status)
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def do_GET(self):
                if self.path == "/health":
                    fake.loading -= 1
                    return self.give(*((503, {}) if fake.loading >= 0 else (200, {"status": "ok"})))
                self.give(200, {"model_path": fake.model_path, "build_info": fake.build})

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                fake.sent.append((self.path, body))
                fake.active += 1
                fake.most_active = max(fake.most_active, fake.active)
                time.sleep(0.002)
                reply = fake.replies.pop(0) if len(fake.replies) > 1 else fake.replies[0]
                fake.active -= 1
                if reply == "hang up":
                    self.connection.close()
                elif isinstance(reply, int):
                    self.give(reply, {"error": {"message": "x"}})
                else:
                    self.give(200, reply)

        self.http = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.http.server_port}"
        threading.Thread(target=self.http.serve_forever, args=(0.01,), daemon=True).start()

    @staticmethod
    def answer(favored="power", text=None, finish="stop", thinking="hm"):
        if text is None:
            text = json.dumps(
                {f: {"reason": "r", "advice": 1 if f == favored else -1} for f in FAMILIES}
            )
        return {
            "id": "chat-1", "model": "file.gguf",
            "choices": [{"finish_reason": finish, "message": {
                "role": "assistant", "content": text, "reasoning_content": thinking}}],
            "usage": {"prompt_tokens": 1000, "completion_tokens": 300},
        }

    def stop(self):
        self.http.shutdown()
        self.http.server_close()


@pytest.fixture
def server(tmp_path):
    model = tmp_path / "model.gguf"
    model.write_bytes(b"weights")
    fake = FakeServer(model)
    yield fake
    fake.stop()
