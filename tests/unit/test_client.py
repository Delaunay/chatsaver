"""Tests for chatsaver/client.py (against a real chatsaver server, fake LLM behind it)."""

import asyncio

import httpx2
import openai
import pytest

import chatsaver.client
from chatsaver.client import AsyncClient, Client, GenerationRestarted, _resumable


class CutOnce(httpx2.BaseTransport):
    """Cuts the first streamed chat completion after ``keep`` SSE events, like a dropped connection."""

    def __init__(self, keep=2):
        self.inner = httpx2.HTTPTransport()
        self.keep = keep
        self.cuts = 0

    def handle_request(self, request):
        response = self.inner.handle_request(request)
        if self.cuts or not request.url.path.endswith("/chat/completions") or b'"stream":true' not in request.read():
            return response
        self.cuts += 1
        keep = self.keep

        class Cut(httpx2.SyncByteStream):
            def __iter__(self):
                buffer = b""
                for piece in response.stream:
                    buffer += piece
                    while b"\n\n" in buffer and keep_events[0] < keep:
                        event, buffer = buffer.split(b"\n\n", 1)
                        keep_events[0] += 1
                        yield event + b"\n\n"
                    if keep_events[0] >= keep:
                        response.close()
                        raise httpx2.ReadError("connection dropped")

        keep_events = [0]
        return httpx2.Response(response.status_code, headers=response.headers, stream=Cut())


def make(url, **kwargs):
    reconnects = []
    client = Client(base_url=url, resume_backoff=0, on_reconnect=lambda e, n: reconnects.append(e), **kwargs)
    client.reconnects = reconnects
    return client


def test_is_an_openai_client(live_server, fake_llm):
    client = make(live_server)
    assert isinstance(client, openai.OpenAI)
    assert client.models.list().data[0].id == "fake-model"
    response = client.chat.completions.create(model="fake-model", messages=[{"role": "user", "content": "hi"}])
    assert response.choices[0].message.content == "echo: hi"
    turn = client.chatsaver.list()[0]
    assert client.chatsaver.turn(turn["id"], 1)["request_id"]  # the idempotency key the client sent


def test_session_conversation(live_server, fake_llm):
    session = make(live_server).session("agent", system="sys")
    assert session.send("one") == "echo: one"
    assert "".join(session.stream("two")) == "echo: two"
    assert [m["content"] for m in session.messages] == ["sys", "one", "echo: one", "two", "echo: two"]
    assert [m["content"] for m in fake_llm.calls[-1]["messages"]] == ["sys", "one", "echo: one", "two"]

    info = session.info()
    assert info["id"] == "agent" and info["turns"] == 2

    # another process resumes the conversation by id
    resumed = chatsaver.client.session("agent", base_url=live_server)
    assert resumed.messages == session.messages
    assert resumed.send("three") == "echo: three"
    assert resumed.info()["turns"] == 3


def test_sessions_are_isolated(live_server, fake_llm):
    client = make(live_server)
    a, b = client.session("a"), client.session("b")
    a.send("for a")
    b.send("for b")
    a.send("again")
    assert [m["content"] for m in fake_llm.calls[-1]["messages"]] == ["for a", "echo: for a", "again"]
    assert client.chatsaver.get("b")["turns"] == 1
    assert client.session().id != client.session().id  # no id: a new session each time


def test_raw_calls_through_a_session_are_recorded_in_it(live_server):
    session = make(live_server).session("raw")
    session.chat.completions.create(model="fake-model", messages=[{"role": "user", "content": "x"}])
    session.chat.completions.create(model="fake-model", messages=[{"role": "user", "content": "unrelated"}])
    assert session.info()["turns"] == 2


def test_stream_resumes_after_connection_drop(live_server, fake_llm):
    cut = CutOnce(keep=2)
    client = make(live_server, http_client=httpx2.Client(transport=cut))
    session = client.session("s")
    pieces = list(session.stream("a b c"))
    assert "".join(pieces) == "echo: a b c"  # nothing lost, nothing repeated
    assert cut.cuts == 1 and len(client.reconnects) == 1
    assert len(fake_llm.calls) == 1  # the reconnection reattached, the LLM generated once
    assert session.info()["turns"] == 1


def test_llm_failure_is_retried_by_the_server(live_server, fake_llm):
    fake_llm.script = ["cut", "ok"]
    session = make(live_server).session("s")
    assert session.send("x") == "echo: x"
    assert len(fake_llm.calls) == 2


def test_sessions_api(live_server):
    client = make(live_server)
    client.session("one").send("hi")
    assert [s["id"] for s in client.chatsaver.list()] == ["one"]
    assert client.chatsaver.turn("one", 1)["status"]["state"] == "done"
    assert client.chatsaver.messages("one")[-1]["content"] == "echo: hi"
    with pytest.raises(openai.NotFoundError):
        client.chatsaver.get("missing")


def test_with_options_keeps_chatsaver_settings(live_server):
    client = make(live_server, resume_retries=7)
    copy = client.with_options(timeout=5)
    assert isinstance(copy, Client) and copy.resume_retries == 7
    assert client.session("x").client.session_id == "x"


def test_resumable_classification():
    request = httpx2.Request("POST", "http://x")
    reset = openai.APIError("restarted", request, body={"type": "chatsaver_reset"})
    assert _resumable(reset)
    assert not _resumable(openai.APIError("other", request, body={"type": "failed"}))
    assert _resumable(openai.APIConnectionError(request=request))
    assert not _resumable(ValueError())


def test_reset_raises_generation_restarted(live_server, monkeypatch):
    from chatsaver.client import _Resume

    resume = _Resume(make(live_server))
    request = httpx2.Request("POST", "http://x")
    with pytest.raises(GenerationRestarted):
        resume.failed(openai.APIError("restarted", request, body={"type": "chatsaver_reset"}))


def test_async_client(live_server, fake_llm):
    async def main():
        client = AsyncClient(base_url=live_server, resume_backoff=0)
        assert isinstance(client, openai.AsyncOpenAI)
        session = await client.session("async", system="sys")
        assert await session.send("one") == "echo: one"
        assert "".join([p async for p in session.stream("two")]) == "echo: two"
        assert (await session.info())["turns"] == 2
        resumed = await client.session("async")
        assert len(resumed.messages) == 5
        await client.close()

    asyncio.run(main())
