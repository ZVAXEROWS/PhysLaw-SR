import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from physlaw.families import FAMILIES


@pytest.fixture(autouse=True)
def no_real_calls(monkeypatch):
    """A test that would reach the real API fails instead."""

    def refuse():
        raise AssertionError("a test tried to use the real API")

    monkeypatch.setattr("physlaw.llm._real_client", refuse)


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
