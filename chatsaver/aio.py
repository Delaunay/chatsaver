"""Small asyncio helpers."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator

TICK = object()  # yielded by :func:`heartbeat` when the source was quiet for ``interval`` seconds


async def heartbeat(source: AsyncIterator, interval: float) -> AsyncIterator:
    """Iterate ``source``, yielding :data:`TICK` every ``interval`` seconds without an item.

    The pending ``__anext__`` is never cancelled by a tick (cancelling it would close an
    async generator), so ``source`` is consumed exactly as if it were iterated directly.
    """
    iterator = source.__aiter__()
    pending = None
    try:
        while True:
            if pending is None:
                pending = asyncio.ensure_future(iterator.__anext__())
            done, _ = await asyncio.wait({pending}, timeout=interval)
            if not done:
                yield TICK
                continue
            pending, finished = None, done.pop()
            try:
                item = finished.result()
            except StopAsyncIteration:
                return
            yield item
    finally:
        if pending is not None:
            pending.cancel()
            await asyncio.gather(pending, return_exceptions=True)
        close = getattr(iterator, "aclose", None)
        if close is not None:
            await close()
