"""Tests for chatsaver/relay/core.py"""

import asyncio
import json

import pytest

from chatsaver.relay.core import (
    CANCELLED,
    DONE,
    FAILED,
    INTERRUPTED,
    Relay,
    RelaySettings,
    chunk_events,
    has_content,
)

from .conftest import FakeChatsaver

U1 = {"role": "user", "content": "one"}


@pytest.fixture
async def relay(relay_settings):
    fake = FakeChatsaver()
    relay = Relay(relay_settings, transport=fake)
    relay.retry_backoff = 0
    relay.fake = fake
    await relay.start(watch_health=False)
    yield relay
    await relay.close()


def text(req):
    return req.result()["message"]["content"]


def test_settings_strip_v1():
    assert RelaySettings(upstream="http://h:1/v1/").upstream_url == "http://h:1"
    assert RelaySettings(upstream="http://h:1").upstream_url == "http://h:1"


def test_chunk_events_and_content():
    chunks = [
        {"choices": [{"index": 0, "delta": {"content": "old"}}]},
        {"_reset": "x"},
        {"choices": [{"index": 0, "delta": {"content": "new"}, "finish_reason": "stop"}]},
        {"choices": [], "usage": {"total_tokens": 1}},
    ]
    events = chunk_events(chunks)
    assert [e["type"] for e in events] == ["delta", "reset", "delta", "finish", "usage"]
    assert has_content(chunks[0]) and not has_content({"choices": [{"delta": {"role": "assistant", "content": ""}}]})


async def test_simple_request(relay):
    req = relay.submit({"messages": [U1], "model": "m"}, {})
    await req.done()
    assert req.state == DONE and text(req) == "echo: one"
    call = relay.fake.calls[0]
    assert call["body"]["stream"] is True and call["headers"]["idempotency-key"] == req.upstream_key
    assert req.session == "s" and req.turn == "1"
    saved = relay.journal.load(req.id)
    assert saved["state"] == DONE and saved["response"]["message"]["content"] == "echo: one"


async def test_link_down_then_back(relay):
    relay.fake.script = ["down", "down", "cut", "ok"]
    req = relay.submit({"messages": [U1]}, {})
    await req.done()
    assert req.state == DONE and text(req) == "echo: one"  # the replayed token is not duplicated
    assert req.reconnects == 3 and len(relay.fake.calls) == 4
    assert len({c["headers"]["idempotency-key"] for c in relay.fake.calls}) == 1  # same identity every time
    kinds = [e["event"] for e in relay.journal.events()]
    assert "request_waiting" in kinds and "request_recovered" in kinds


async def test_gives_up_after_max_wait(relay):
    relay.settings.max_wait = 0
    relay.fake.script = ["down", "down"]
    req = relay.submit({"messages": [U1]}, {})
    await req.done()
    assert req.state == FAILED and req.error_status == 504 and "unreachable" in req.error


async def test_restart_resets_partial_answer(relay):
    relay.fake.script = ["reset", "ok"]
    req = relay.submit({"messages": [U1]}, {})
    await req.done()
    assert req.state == DONE and text(req) == "echo: one"
    assert any("_reset" in c for c in req.chunks)


async def test_restart_missed_while_disconnected(relay):
    relay.fake.script = ["cut", "ok"]
    req = relay.submit({"messages": [U1]}, {})

    async def bump_offset():  # the server restarted the generation while we were cut off
        while not relay.fake.calls:
            await asyncio.sleep(0.001)
        relay.fake.offset = 42

    await asyncio.gather(bump_offset(), req.done())
    assert text(req) == "echo: one"
    assert any("_reset" in c for c in req.chunks)


async def test_rejected_request_is_not_retried(relay):
    relay.fake.script = [401]
    req = relay.submit({"messages": [U1]}, {})
    await req.done()
    assert req.state == FAILED and req.error_status == 401 and len(relay.fake.calls) == 1
    assert req.error_body["error"]["message"] == "status 401"


async def test_generation_failures_are_bounded(relay):
    relay.settings.max_failures = 1
    relay.fake.script = [503, 503, "ok"]
    req = relay.submit({"messages": [U1]}, {})
    await req.done()
    assert req.state == FAILED and req.failures == 2


async def test_dedup(relay):
    first = relay.submit({"messages": [U1]}, {})
    assert relay.submit({"messages": [U1]}, {}) is first  # in flight
    await first.done()
    assert relay.submit({"messages": [U1]}, {}) is first  # done, within the window
    assert relay.submit({"messages": [U1], "temperature": 1}, {}) is not first
    keyed = relay.submit({"messages": [U1]}, {"idempotency-key": "k"})
    assert keyed is not first and keyed.upstream_key == "k"
    assert relay.submit({"messages": [{"role": "user", "content": "x"}]}, {"idempotency-key": "k"}) is keyed
    relay.settings.dedup_window = 0
    assert relay.submit({"messages": [U1]}, {}) is not first


async def test_failed_request_is_not_reused(relay):
    relay.fake.script = [400]
    first = relay.submit({"messages": [U1]}, {})
    await first.done()
    second = relay.submit({"messages": [U1]}, {})
    await second.done()
    assert second is not first and second.state == DONE


async def test_auth_headers(relay):
    agent = {"authorization": "Bearer agent", "x-custom": "1", "host": "h", "x-request-id": "r"}
    req = relay.submit({"messages": [U1]}, agent)
    await req.done()
    headers = relay.fake.calls[-1]["headers"]
    assert headers["authorization"] == "Bearer agent" and headers["x-custom"] == "1"
    assert headers["idempotency-key"] == "r" and "x-request-id" not in headers

    agent = {"authorization": "Bearer agent"}
    relay.settings.upstream_api_key = "up"
    req = relay.submit({"messages": [U1], "seed": 1}, agent)
    await req.done()
    assert relay.fake.calls[-1]["headers"]["authorization"] == "Bearer up"

    relay.settings.upstream_api_key = ""
    relay.settings.api_key = "relay-key"  # the agent's key is the relay's: not passed on
    req = relay.submit({"messages": [U1], "seed": 2}, agent)
    await req.done()
    assert "authorization" not in relay.fake.calls[-1]["headers"]


async def test_cancel(relay):
    relay.fake.script = ["hold"]
    req = relay.submit({"messages": [U1]}, {})
    while not req.chunks:
        await asyncio.sleep(0.001)
    assert await relay.cancel(req)
    assert req.state == CANCELLED
    assert relay.fake.other[-1].url.path == "/sessions/s/turns/1/cancel"
    assert not await relay.cancel(req)


async def test_health_events(relay):
    assert await relay.check_health()
    relay.fake.down = True
    assert not await relay.check_health()
    relay.fake.down = False
    assert await relay.check_health()
    kinds = [e["event"] for e in relay.journal.events()]
    assert kinds[:2] == ["upstream_up", "upstream_down"]
    assert relay.status()["health"]["ok"] is True


async def test_send_retries_until_up(relay):
    relay.fake.down = True

    async def come_back():
        await asyncio.sleep(0.05)
        relay.fake.down = False

    task = asyncio.create_task(come_back())
    response = await relay.send("GET", "/v1/models", {}, b"", wait=5)
    await task
    assert response.status_code == 200
    await response.aclose()


async def test_journal_survives_restart(relay_settings):
    fake = FakeChatsaver()
    fake.script = ["hold"]
    relay = Relay(relay_settings, transport=fake)
    await relay.start(watch_health=False)
    req = relay.submit({"messages": [U1]}, {})
    while not req.chunks:
        await asyncio.sleep(0.001)
    await relay.close()
    assert req.state == INTERRUPTED

    again = Relay(relay_settings, transport=FakeChatsaver())
    await again.start(watch_health=False)
    listed = again.list()
    assert listed[0]["id"] == req.id and listed[0]["state"] == INTERRUPTED
    assert again.get(req.id)["request"]["messages"] == [U1]
    assert again.get("../x") is None
    await again.close()
    raw = json.loads((again.journal.requests_dir / f"{req.id}.json").read_text())
    assert raw["session"] == "s"
