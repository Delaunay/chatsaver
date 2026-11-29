"""A fake chatsaver for the relay tests."""

import asyncio
import json

import httpx
import pytest
from fastapi.testclient import TestClient

from chatsaver.relay.app import create_relay_app
from chatsaver.relay.core import RelaySettings


class FakeStream(httpx.AsyncByteStream):
    def __init__(self, tokens, cut=None, reset=None, hold=None, delay=0.0):
        self.tokens, self.cut, self.reset, self.hold, self.delay = tokens, cut, reset, hold, delay

    async def __aiter__(self):
        def line(payload):
            return f"data: {json.dumps(payload)}\n\n".encode()

        def chunk(delta=None, finish=None):
            return line(
                {
                    "id": "chatcmpl-s-1",
                    "model": "fake",
                    "choices": [{"index": 0, "delta": delta or {}, "finish_reason": finish}],
                }
            )

        yield chunk({"role": "assistant", "content": ""})
        await asyncio.sleep(self.delay)  # prefill
        for i, token in enumerate(self.tokens):
            if self.cut == i:
                raise httpx.ReadError("tunnel closed")
            if self.reset == i:
                yield line({"error": {"message": "LLM crashed", "type": "chatsaver_reset"}})
                return
            if self.hold is not None and i == 1:
                await self.hold.wait()
            yield chunk({"content": token})
        yield chunk(finish="stop")
        yield line({"id": "chatcmpl-s-1", "choices": [], "usage": {"total_tokens": 3}})
        yield b"data: [DONE]\n\n"


class FakeChatsaver(httpx.AsyncBaseTransport):
    """``script``: behaviour of the next chat calls: ``ok``, ``down`` (connection refused),
    ``cut`` (drops after the first token), ``reset`` (generation restarts after one token),
    ``hold`` (waits on ``release`` after one token), ``slow`` (0.2s before the first token),
    or an HTTP status."""

    def __init__(self):
        self.script = []
        self.calls = []
        self.other = []
        self.offset = 0
        self.down = False
        self.release = asyncio.Event()

    async def handle_async_request(self, request):
        if self.down:
            raise httpx.ConnectError("connection refused")
        if request.url.path == "/health":
            return httpx.Response(200, json={"status": "ok"})
        if request.url.path != "/v1/chat/completions":
            self.other.append(request)
            return httpx.Response(200, json={"path": request.url.path, "auth": request.headers.get("authorization")})
        mode = self.script.pop(0) if self.script else "ok"
        body = json.loads(request.content)
        if (body.get("n") or 1) > 1:
            return httpx.Response(200, json={"path": request.url.path, "n": body["n"]})
        self.calls.append({"body": body, "headers": dict(request.headers), "mode": mode})
        if mode == "down":
            raise httpx.ConnectError("connection refused")
        if isinstance(mode, int):
            return httpx.Response(mode, json={"error": {"message": f"status {mode}", "type": "x"}})
        tokens = ["echo:", " ", str(body["messages"][-1]["content"])]
        stream = FakeStream(
            tokens,
            cut=1 if mode == "cut" else None,
            reset=1 if mode == "reset" else None,
            hold=self.release if mode == "hold" else None,
            delay=0.2 if mode == "slow" else 0.0,
        )
        headers = {
            "content-type": "text/event-stream",
            "x-chatsaver-session": "s",
            "x-chatsaver-turn": "1",
            "x-chatsaver-offset": str(self.offset),
        }
        if mode == "reset":
            self.offset += 10
        return httpx.Response(200, headers=headers, stream=stream)


@pytest.fixture
def fake_chatsaver():
    return FakeChatsaver()


@pytest.fixture
def relay_settings(tmp_path):
    return RelaySettings(
        upstream="http://chatsaver:8000/v1",
        relay_dir=str(tmp_path / "relay"),
        retry_interval=0.01,
        health_interval=0,
        first_byte_wait=1,
        keepalive=0.05,
        forward_wait=1,
    )


@pytest.fixture
def relay_client(relay_settings, fake_chatsaver):
    app = create_relay_app(relay_settings, transport=fake_chatsaver)
    with TestClient(app) as c:
        app.state.relay.retry_backoff = 0
        yield c
