"""Shared test fixtures."""

import asyncio
import json
import socket
import threading
import time

import httpx
import pytest
from fastapi.testclient import TestClient

from chatsaver.server.app import create_app
from chatsaver.settings import Settings


class FakeStream(httpx.AsyncByteStream):
    def __init__(self, llm, mode, tokens):
        self.llm, self.mode, self.tokens = llm, mode, tokens

    async def __aiter__(self):
        def line(delta=None, finish=None, usage=None):
            payload = {"choices": [] if usage else [{"index": 0, "delta": delta or {}, "finish_reason": finish}]}
            if usage:
                payload["usage"] = usage
            return f"data: {json.dumps(payload)}\n\n".encode()

        yield line({"role": "assistant", "content": ""})
        for i, token in enumerate(self.tokens):
            if self.mode == "cut" and i == 1:
                raise httpx.ReadError("connection to the LLM lost")
            if self.mode == "hold" and i == 1:
                while not self.llm.release.is_set():
                    await asyncio.sleep(0.01)
            yield line({"content": token})
        if self.mode == "truncated":
            return
        yield line(finish="stop")
        yield line(usage={"prompt_tokens": 3, "completion_tokens": len(self.tokens), "total_tokens": 3})
        yield b"data: [DONE]\n\n"


class FakeLLM(httpx.AsyncBaseTransport):
    """An OpenAI-compatible LLM server: answers ``echo: <last message content>``.

    ``script`` lists the behaviour of the next calls: ``ok``, ``cut`` (connection drops
    mid-stream), ``hold`` (blocks after the first token until ``release`` is set),
    ``truncated`` (stream ends without finish_reason), or an HTTP status code.
    """

    def __init__(self):
        self.script = []
        self.calls = []
        self.release = threading.Event()

    async def handle_async_request(self, request):
        if request.url.path in ("/health",):
            return httpx.Response(200, json={})
        if request.url.path == "/v1/models":
            return httpx.Response(200, json={"object": "list", "data": [{"id": "fake-model"}]})
        if request.url.path != "/v1/chat/completions":
            body = json.loads(request.content or b"{}")
            query = request.url.query.decode()
            return httpx.Response(200, json={"path": request.url.path, "echo": body, "query": query})
        body = json.loads(request.content)
        self.calls.append(body)
        if body.get("n", 1) > 1:
            return httpx.Response(200, json={"choices": [{"index": i} for i in range(body["n"])]})
        mode = self.script.pop(0) if self.script else "ok"
        if isinstance(mode, int):
            return httpx.Response(mode, text=f"error {mode}")
        tokens = ["echo:", " ", str(body["messages"][-1]["content"])]
        return httpx.Response(200, headers={"content-type": "text/event-stream"}, stream=FakeStream(self, mode, tokens))


@pytest.fixture
def fake_llm():
    return FakeLLM()


@pytest.fixture
def settings(tmp_path):
    return Settings(sessions_dir=str(tmp_path / "sessions"), upstream="http://fake-llm", stall_timeout=5)


@pytest.fixture
def client(settings, fake_llm):
    app = create_app(settings, transport=fake_llm)
    with TestClient(app) as c:
        app.state.engine.retry_backoff = 0
        yield c


def _wait_for(predicate, timeout=5.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        value = predicate()
        if value:
            return value
        time.sleep(0.01)
    raise AssertionError("condition not reached")


@pytest.fixture
def wait_for():
    return _wait_for


@pytest.fixture
def live_server(settings, fake_llm):
    """chatsaver running for real (uvicorn, own thread) in front of the fake LLM; yields its /v1 URL."""
    import uvicorn

    app = create_app(settings, transport=fake_llm)
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning"))
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    _wait_for(lambda: server.started, timeout=10)
    app.state.engine.retry_backoff = 0
    yield f"http://127.0.0.1:{port}/v1"
    server.should_exit = True
    thread.join(timeout=10)
