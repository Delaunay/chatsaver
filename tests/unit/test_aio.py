"""Tests for chatsaver/aio.py"""

import asyncio

from chatsaver.aio import TICK, heartbeat


async def slow(items, delay):
    for item in items:
        await asyncio.sleep(delay)
        yield item


async def test_ticks_without_losing_items():
    out = [x async for x in heartbeat(slow([1, 2], 0.05), 0.01)]
    assert [x for x in out if x is not TICK] == [1, 2]
    assert out.count(TICK) >= 4


async def test_no_tick_when_fast():
    assert [x async for x in heartbeat(slow([1, 2, 3], 0), 1.0)] == [1, 2, 3]


async def test_early_exit_closes_source():
    closed = []

    async def source():
        try:
            yield 1
            await asyncio.sleep(10)
            yield 2
        finally:
            closed.append(True)

    stream = heartbeat(source(), 0.01)
    assert await anext(stream) == 1
    assert await anext(stream) is TICK
    await stream.aclose()
    assert closed == [True]
