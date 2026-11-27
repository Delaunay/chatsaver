"""Tests for chatsaver/engine.py"""

import pytest

from chatsaver.engine import Engine, UpstreamError, accumulate
from chatsaver.store import CANCELLED, DONE, FAILED, INTERRUPTED, SessionStore


def test_accumulate():
    events = [
        {"type": "delta", "delta": {"content": "lost"}},
        {"type": "reset", "reason": "x"},
        {"type": "delta", "delta": {"reasoning_content": "think"}},
        {"type": "delta", "delta": {"content": "Hel"}},
        {
            "type": "delta",
            "delta": {"content": "lo", "tool_calls": [{"index": 0, "id": "c1", "function": {"name": "f"}}]},
        },  # noqa: E501
        {"type": "delta", "delta": {"tool_calls": [{"index": 0, "function": {"arguments": '{"a":'}}]}},
        {"type": "delta", "delta": {"tool_calls": [{"index": 0, "function": {"arguments": "1}"}}]}},
        {"type": "finish", "finish_reason": "tool_calls"},
        {"type": "usage", "usage": {"total_tokens": 4}},
    ]
    result = accumulate(events)
    assert result["message"]["content"] == "Hello"
    assert result["message"]["reasoning_content"] == "think"
    assert result["message"]["tool_calls"] == [
        {"id": "c1", "type": "function", "function": {"name": "f", "arguments": '{"a":1}'}}
    ]
    assert result["finish_reason"] == "tool_calls"
    assert result["usage"] == {"total_tokens": 4}


def test_upstream_error_retryable():
    assert UpstreamError("x").retryable
    assert UpstreamError("x", 503).retryable
    assert not UpstreamError("x", 400).retryable


@pytest.fixture
async def engine(settings, fake_llm):
    eng = Engine(SessionStore(settings.sessions_dir), settings, transport=fake_llm)
    eng.retry_backoff = 0
    await eng.start()
    yield eng
    await eng.close()


async def collect(eng, turn, offset=0):
    return [event async for _, event in eng.follow(turn, offset)]


async def test_turn_and_history(engine, fake_llm):
    session = engine.store.create("s", system="sys")
    turn = engine.submit(session, [{"role": "user", "content": "one"}], request_id="r1")
    await engine.wait(turn)
    assert turn.state == DONE
    assert turn.response["message"]["content"] == "echo: one"
    assert fake_llm.calls[0]["model"] == "fake-model"  # resolved from /v1/models

    turn2 = engine.submit(session, [{"role": "user", "content": "two"}])
    await engine.wait(turn2)
    assert [m["content"] for m in fake_llm.calls[1]["messages"]] == ["sys", "one", "echo: one", "two"]
    assert [m["content"] for m in session.history()][-1] == "echo: two"


async def test_idempotent_request_id(engine, fake_llm):
    session = engine.store.create("s")
    turn = engine.submit(session, [{"role": "user", "content": "x"}], request_id="same")
    again = engine.submit(session, [{"role": "user", "content": "x"}], request_id="same")
    assert again.index == turn.index
    await engine.wait(turn)
    assert len(fake_llm.calls) == 1


async def test_follow_replays_from_offset(engine):
    session = engine.store.create("s")
    turn = engine.submit(session, [{"role": "user", "content": "x"}])
    events = await collect(engine, turn)
    assert events[-1] == {"type": "end", "state": DONE, "error": None}
    tail = await collect(engine, turn, offset=2)  # after completion: replayed from disk
    assert tail == events[2:]


async def test_retry_after_connection_drop(engine, fake_llm):
    fake_llm.script = ["cut", "ok"]
    session = engine.store.create("s")
    turn = engine.submit(session, [{"role": "user", "content": "x"}])
    events = await collect(engine, turn)
    assert any(e["type"] == "reset" for e in events)
    assert turn.state == DONE and turn.status["attempt"] == 2
    assert turn.response["message"]["content"] == "echo: x"


async def test_truncated_stream_is_retried(engine, fake_llm):
    fake_llm.script = ["truncated", "ok"]
    turn = engine.submit(engine.store.create("s"), [{"role": "user", "content": "x"}])
    await engine.wait(turn)
    assert turn.state == DONE and len(fake_llm.calls) == 2


async def test_client_error_is_not_retried(engine, fake_llm):
    fake_llm.script = [400]
    turn = engine.submit(engine.store.create("s"), [{"role": "user", "content": "x"}])
    await engine.wait(turn)
    assert turn.state == FAILED and "400" in turn.status["error"]
    assert len(fake_llm.calls) == 1


async def test_gives_up_after_max_retries(engine, fake_llm, settings):
    fake_llm.script = [500] * (settings.max_retries + 1)
    turn = engine.submit(engine.store.create("s"), [{"role": "user", "content": "x"}])
    await engine.wait(turn)
    assert turn.state == FAILED and turn.status["attempt"] == settings.max_retries + 1


async def test_continue_partial(engine, fake_llm):
    fake_llm.script = [400]
    turn = engine.submit(engine.store.create("s"), [{"role": "user", "content": "x"}])
    await engine.wait(turn)
    turn.chunks_path.write_text('{"type": "delta", "delta": {"content": "partial "}}\n')
    engine.retry(turn, continue_partial=True)
    await engine.wait(turn)
    body = fake_llm.calls[-1]
    assert body["messages"][-1] == {"role": "assistant", "content": "partial "}
    assert body["continue_final_message"] is True
    assert turn.response["message"]["content"].startswith("partial echo:")


async def test_cancel_and_busy(engine, fake_llm):
    from chatsaver.engine import Busy

    fake_llm.script = ["hold"]
    session = engine.store.create("s")
    turn = engine.submit(session, [{"role": "user", "content": "x"}])
    with pytest.raises(Busy):
        engine.submit(session, [{"role": "user", "content": "y"}])
    assert await engine.cancel(turn)
    assert turn.state == CANCELLED


async def test_shutdown_marks_interrupted_and_resumes(settings, fake_llm):
    fake_llm.script = ["hold"]
    eng = Engine(SessionStore(settings.sessions_dir), settings, transport=fake_llm)
    turn = eng.submit(eng.store.create("s"), [{"role": "user", "content": "x"}], request_id="r")
    import asyncio

    while not turn.chunks():
        await asyncio.sleep(0.01)
    await eng.close()
    assert turn.state == INTERRUPTED

    # a new wrapper process: the client resubmits the same request_id and gets its answer
    eng2 = Engine(SessionStore(settings.sessions_dir), settings, transport=fake_llm)
    await eng2.start()
    session = eng2.store.get("s")
    again = eng2.submit(session, [{"role": "user", "content": "x"}], request_id="r")
    assert again.index == turn.index
    events = await collect(eng2, again)
    await eng2.close()
    assert again.state == DONE
    assert events[0]["type"] == "delta"  # the partial answer is still in the log...
    assert any(e["type"] == "reset" for e in events)  # ...followed by a reset
    assert again.response["message"]["content"] == "echo: x"


async def test_sessions_run_in_parallel(engine, fake_llm):
    import asyncio

    fake_llm.script = ["hold", "hold"]
    a = engine.submit(engine.store.create("a"), [{"role": "user", "content": "from a"}])
    b = engine.submit(engine.store.create("b"), [{"role": "user", "content": "from b"}])
    while not (a.chunks() and b.chunks()):  # both generating at the same time
        await asyncio.sleep(0.01)
    assert a.state == b.state == "running"
    fake_llm.release.set()
    await engine.wait(a)
    await engine.wait(b)
    assert a.response["message"]["content"] == "echo: from a"
    assert b.response["message"]["content"] == "echo: from b"

    # appending to an existing session picks up its own history only
    c = engine.submit(engine.store.get("a"), [{"role": "user", "content": "again"}])
    await engine.wait(c)
    assert [m["content"] for m in fake_llm.calls[-1]["messages"]] == ["from a", "echo: from a", "again"]
