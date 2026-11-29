"""The relay: keeps agent requests alive while the link to chatsaver is down.

Runs next to the agent (laptop). The agent talks to the relay on localhost, the relay
talks to chatsaver through the SSH tunnel::

    agent ──▶ relay (laptop) ──▶ SSH tunnel ──▶ chatsaver (compute node) ──▶ LLM

Every chat completion becomes a :class:`RelayRequest` pulled from chatsaver by a
background task, independently of the agent's connection (like a turn in the engine):

- the request goes upstream with an ``Idempotency-Key``. When the tunnel drops, the task
  keeps retrying (for up to ``max_wait``, e.g. while you redo the SSH login with MFA),
  and chatsaver reattaches it to the generation in progress. Nothing is generated twice.
- chunks chatsaver replays on reconnection are dropped, so the agent sees every chunk once.
  The agent's connection stays open the whole time, with ``: keepalive`` SSE comments.
- an agent that gave up and resends the same request (same messages and params, or same
  ``Idempotency-Key``) reattaches to the same relay request.
- every request (prompt, answer, connection errors, reconnections) is written to
  ``<relay_dir>/requests/<id>.json``; tunnel up/down events go to ``<relay_dir>/events.jsonl``.
"""

from __future__ import annotations

import asyncio
import json
import os
import time
import uuid
from collections.abc import AsyncIterator
from dataclasses import dataclass, field
from pathlib import Path

import httpx

from chatsaver.engine import accumulate
from chatsaver.matcher import request_key

PENDING, CONNECTING, STREAMING, WAITING = "pending", "connecting", "streaming", "waiting"
DONE, FAILED, CANCELLED, INTERRUPTED = "done", "failed", "cancelled", "interrupted"
ACTIVE = (PENDING, CONNECTING, STREAMING, WAITING)

KEY_HEADER = "Idempotency-Key"
OFFSET_HEADER = "x-chatsaver-offset"
# never copied from the agent's request to chatsaver
_HOP_HEADERS = {
    "host",
    "content-length",
    "connection",
    "keep-alive",
    "transfer-encoding",
    "content-encoding",
    "accept-encoding",
    "idempotency-key",
    "x-request-id",
}


def default_relay_dir() -> str:
    data_home = os.environ.get("XDG_DATA_HOME") or str(Path.home() / ".local" / "share")
    return str(Path(data_home) / "chatsaver" / "relay")


@dataclass
class RelaySettings:
    upstream: str = "http://localhost:8000"  # chatsaver's URL, as seen from here (through the tunnel)
    relay_dir: str = field(default_factory=default_relay_dir)  # Journal of requests and connection events
    api_key: str = ""  # Key agents must send to the relay (empty: no authentication)
    upstream_api_key: str = ""  # Key sent to chatsaver (empty: pass on the agent's own Authorization)
    max_wait: float = 86400.0  # Seconds a request keeps retrying while chatsaver is unreachable
    max_failures: int = 3  # Generation failures reported by chatsaver before the request fails
    read_timeout: float = 60.0  # No byte from chatsaver (keepalives included) for that long: reconnect
    retry_interval: float = 5.0  # Longest wait between two reconnection attempts
    forward_wait: float = 300.0  # Seconds other /v1 calls (models, embeddings...) retry an unreachable upstream
    dedup_window: float = 600.0  # Identical requests within that many seconds reattach (0: off)
    first_byte_wait: float = 10.0  # Wait that long for chatsaver's answer before committing a 200 to the agent
    keepalive: float = 15.0  # SSE comment sent to the agent after that many idle seconds
    health_interval: float = 10.0  # Seconds between two checks of chatsaver's /health

    @property
    def upstream_url(self) -> str:
        url = self.upstream.rstrip("/")
        return url[: -len("/v1")] if url.endswith("/v1") else url


def new_request_id() -> str:
    return time.strftime("%Y%m%d-%H%M%S-") + uuid.uuid4().hex[:8]


class Fatal(Exception):
    """chatsaver refused the request (bad key, bad request): retrying cannot help."""

    def __init__(self, status: int, body):
        super().__init__(f"HTTP {status}: {body}")
        self.status = status
        self.body = body


class GenerationFailed(Exception):
    """chatsaver answered, but the generation failed on its side."""


class Lost(Exception):
    """The connection ended before the generation did."""


class Restarted(Exception):
    """chatsaver restarted the generation (LLM crash or stall)."""


def chunk_events(chunks: list[dict]) -> list[dict]:
    """Relay chunks as engine events, so :func:`chatsaver.engine.accumulate` can fold them."""
    events = []
    for payload in chunks:
        if "_reset" in payload:
            events.append({"type": "reset"})
            continue
        for choice in payload.get("choices") or []:
            if choice.get("index", 0) != 0:
                continue
            if choice.get("delta"):
                events.append({"type": "delta", "delta": choice["delta"]})
            if choice.get("finish_reason"):
                events.append({"type": "finish", "finish_reason": choice["finish_reason"]})
        if payload.get("usage"):
            events.append({"type": "usage", "usage": payload["usage"]})
    return events


def has_content(payload: dict) -> bool:
    for choice in payload.get("choices") or []:
        delta = choice.get("delta") or {}
        if any(v not in (None, "") for k, v in delta.items() if k != "role"):
            return True
    return False


class RelayRequest:
    def __init__(self, relay: Relay, body: dict, headers: dict[str, str], key: str, explicit_key: bool):
        self.relay = relay
        self.id = new_request_id()
        self.key = key  # relay identity: agent's key, or hash of messages + params
        # identity sent to chatsaver: the agent's own key, or a fresh one (a hash would make chatsaver
        # return this answer forever to anyone asking the same thing, even past the dedup window)
        self.upstream_key = key if explicit_key else uuid.uuid4().hex
        self.body = body
        self.headers = headers
        self.created = self.updated = time.time()
        self.state = PENDING
        self.chunks: list[dict] = []
        self.connections = 0  # connections opened to chatsaver
        self.reconnects = 0  # connections lost and reopened
        self.failures = 0  # generation failures reported by chatsaver
        self.errors: list[dict] = []
        self.error: str | None = None
        self.error_status: int | None = None
        self.error_body = None
        self.waiting_since: float | None = None
        self.session: str | None = None
        self.turn: str | None = None
        self.followers = 0
        self.task: asyncio.Task | None = None
        self._changed = asyncio.Event()
        self._saved = 0.0

    # -- state -------------------------------------------------------------------
    @property
    def finished(self) -> bool:
        return self.state not in ACTIVE

    def set_state(self, state: str, error: str | None = None) -> None:
        if state == self.state and error is None:
            return
        self.state = state
        if error is not None:
            self.error = error
        self.updated = time.time()
        self.save()
        self._wake()

    def note_error(self, error: str) -> None:
        self.errors.append({"time": time.time(), "error": error})
        del self.errors[:-50]  # a day of a dead tunnel must not fill the journal

    def emit(self, payload: dict) -> None:
        self.chunks.append(payload)
        self.updated = time.time()
        if self.updated - self._saved > 5:  # partial answer on disk, throttled
            self.save()
        self._wake()

    def _wake(self) -> None:
        changed, self._changed = self._changed, asyncio.Event()
        changed.set()

    async def wait(self, offset: int, timeout: float | None = None) -> None:
        """Until there is a chunk at ``offset`` or the request finished (or ``timeout``)."""
        if len(self.chunks) > offset or self.finished:
            return
        try:
            await asyncio.wait_for(self._changed.wait(), timeout)
        except TimeoutError:
            pass

    def resume_point(self) -> int:
        """Index right after the last restart: where a new follower starts (older chunks are stale)."""
        for i in range(len(self.chunks) - 1, -1, -1):
            if "_reset" in self.chunks[i]:
                return i + 1
        return 0

    async def follow(self, offset: int = 0) -> AsyncIterator[dict]:
        """Every chunk from ``offset``, then the new ones until the request finishes."""
        while True:
            while offset < len(self.chunks):
                offset += 1
                yield self.chunks[offset - 1]
            if self.finished:
                return
            await self.wait(offset)

    async def done(self) -> RelayRequest:
        while not self.finished:
            await self.wait(len(self.chunks) + 1)
        return self

    # -- views -------------------------------------------------------------------
    def result(self) -> dict:
        return accumulate(chunk_events(self.chunks))

    def completion_id(self) -> str:
        for payload in self.chunks:
            if payload.get("id"):
                return payload["id"]
        return f"chatcmpl-relay-{self.id}"

    def summary(self) -> dict:
        messages = self.body.get("messages") or []
        last = messages[-1] if messages else {}
        content = last.get("content")
        preview = content if isinstance(content, str) else json.dumps(content)[:200] if content else ""
        return {
            "id": self.id,
            "state": self.state,
            "created": self.created,
            "updated": self.updated,
            "model": self.body.get("model"),
            "messages": len(messages),
            "preview": (preview or "")[:200],
            "connections": self.connections,
            "reconnects": self.reconnects,
            "failures": self.failures,
            "error": self.error,
            "waiting_since": self.waiting_since,
            "session": self.session,
            "turn": self.turn,
            "followers": self.followers,
        }

    def to_json(self) -> dict:
        return {
            **self.summary(),
            "key": self.key,
            "upstream_key": self.upstream_key,
            "request": self.body,
            "response": self.result(),
            "errors": self.errors,
            "error_status": self.error_status,
        }

    def save(self) -> None:
        self._saved = time.time()
        self.relay.journal.save(self.to_json())


class Journal:
    """``<relay_dir>/requests/<id>.json`` (one per request) and ``<relay_dir>/events.jsonl``."""

    def __init__(self, root: str):
        self.root = Path(root)
        self.requests_dir = self.root / "requests"
        self.requests_dir.mkdir(parents=True, exist_ok=True)
        self.events_path = self.root / "events.jsonl"

    def save(self, record: dict) -> None:
        path = self.requests_dir / f"{record['id']}.json"
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(record, default=str))
        tmp.replace(path)  # atomic: a crash never leaves half a file

    def load(self, request_id: str) -> dict | None:
        path = self.requests_dir / f"{request_id}.json"
        if "/" in request_id or not path.is_file():
            return None
        return json.loads(path.read_text())

    def ids(self) -> list[str]:
        return sorted((p.stem for p in self.requests_dir.glob("*.json")), reverse=True)

    def log(self, event: dict) -> None:
        with open(self.events_path, "a", encoding="utf-8") as fp:
            fp.write(json.dumps(event, default=str) + "\n")

    def events(self, limit: int = 200) -> list[dict]:
        if not self.events_path.is_file():
            return []
        lines = self.events_path.read_text().splitlines()[-limit:]
        return [json.loads(line) for line in reversed(lines) if line.strip()]


class Relay:
    def __init__(self, settings: RelaySettings, transport: httpx.AsyncBaseTransport | None = None):
        self.settings = settings
        self.journal = Journal(settings.relay_dir)
        self.requests: dict[str, RelayRequest] = {}  # this run's requests, by id
        self.by_key: dict[str, RelayRequest] = {}
        self.history: list[dict] = []  # summaries of earlier runs' requests (from the journal)
        self.retry_backoff = 0.5
        self.health: dict = {"ok": None, "since": time.time(), "checked": None, "last_ok": None, "error": None}
        self.client = httpx.AsyncClient(
            base_url=settings.upstream_url,
            transport=transport,
            timeout=httpx.Timeout(connect=10.0, read=settings.read_timeout, write=60.0, pool=60.0),
        )
        self._health_task: asyncio.Task | None = None
        self._closing = False

    # -- lifecycle -----------------------------------------------------------------
    async def start(self, watch_health: bool = True) -> None:
        for record in self._records(self.journal.ids()[:1000]):
            if record.get("state") in ACTIVE:
                # the relay died mid-request; the answer may still be in chatsaver (session/turn)
                record["state"] = INTERRUPTED
                record["error"] = "the relay stopped while the request was in flight"
                self.journal.save(record)
            self.history.append(self._summary_of(record))
        self.event("relay_started", upstream=self.settings.upstream_url)
        if watch_health:
            self._health_task = asyncio.create_task(self._watch_health())

    def _records(self, ids: list[str]) -> list[dict]:
        records = []
        for request_id in ids:
            try:
                record = self.journal.load(request_id)
            except (OSError, json.JSONDecodeError):
                continue
            if record is not None:
                records.append(record)
        return records

    @staticmethod
    def _summary_of(record: dict) -> dict:
        return {k: v for k, v in record.items() if k not in ("request", "response", "errors", "key", "upstream_key")}

    async def close(self) -> None:
        self._closing = True
        if self._health_task is not None:
            self._health_task.cancel()
            await asyncio.gather(self._health_task, return_exceptions=True)
        tasks = [r.task for r in self.requests.values() if r.task is not None and not r.task.done()]
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        for request in self.requests.values():
            if not request.finished:
                request.set_state(INTERRUPTED, "the relay shut down while the request was in flight")
        await self.client.aclose()

    def event(self, kind: str, **fields) -> None:
        self.journal.log({"time": time.time(), "event": kind, **fields})

    # -- upstream health -------------------------------------------------------------
    async def check_health(self) -> bool:
        try:
            response = await self.client.get("/health", timeout=5.0)
            ok, error = response.status_code == 200, None if response.status_code == 200 else response.status_code
        except httpx.HTTPError as exc:
            ok, error = False, f"{type(exc).__name__}: {exc}"
        self.set_health(ok, error)
        return ok

    def set_health(self, ok: bool, error=None) -> None:
        now = time.time()
        previous = self.health["ok"]
        if ok != previous:
            if previous is not None:
                down_for = now - self.health["since"]
                kind = "upstream_up" if ok else "upstream_down"
                fields = {"after": round(down_for, 1)} if ok else {"error": str(error)}
                self.event(kind, **fields)
            self.health["since"] = now
        self.health.update(ok=ok, checked=now, error=None if ok else str(error))
        if ok:
            self.health["last_ok"] = now

    async def _watch_health(self) -> None:
        while True:
            await self.check_health()
            await asyncio.sleep(self.settings.health_interval)

    # -- requests --------------------------------------------------------------------
    def find(self, request_id: str) -> RelayRequest | None:
        return self.requests.get(request_id)

    def submit(self, body: dict, headers: dict[str, str]) -> RelayRequest:
        """Start (or reattach to) the relay request for this chat completion body."""
        explicit = headers.get("idempotency-key") or headers.get("x-request-id")
        params = {k: v for k, v in body.items() if k != "messages"}
        key = explicit or request_key(body.get("messages") or [], params)
        existing = self.by_key.get(key)
        if existing is not None:
            fresh = time.time() - existing.updated <= (float("inf") if explicit else self.settings.dedup_window)
            if not existing.finished or (existing.state == DONE and fresh and (explicit or self.settings.dedup_window)):
                return existing
        request = RelayRequest(self, body, headers, key, explicit_key=bool(explicit))
        self.requests[request.id] = request
        self.by_key[key] = request
        request.save()
        request.task = asyncio.create_task(self._pump(request))
        self._prune()
        return request

    def _prune(self, keep: int = 500) -> None:
        """Forget the oldest finished requests (they stay in the journal)."""
        if len(self.requests) <= keep:
            return
        for request_id in list(self.requests)[: len(self.requests) - keep]:
            request = self.requests[request_id]
            if request.finished:
                del self.requests[request_id]
                self.history.insert(0, self._summary_of(request.to_json()))
                if self.by_key.get(request.key) is request:
                    del self.by_key[request.key]

    async def cancel(self, request: RelayRequest) -> bool:
        if request.finished:
            return False
        if request.task is not None:
            request.task.cancel()
            await asyncio.gather(request.task, return_exceptions=True)
        if request.session and request.turn:
            try:  # stop the generation on the GPU too
                await self.client.post(
                    f"/sessions/{request.session}/turns/{request.turn}/cancel", headers=self.auth(request.headers)
                )
            except httpx.HTTPError:
                pass
        return True

    def auth(self, agent_headers: dict[str, str]) -> dict[str, str]:
        if self.settings.upstream_api_key:
            return {"Authorization": f"Bearer {self.settings.upstream_api_key}"}
        if self.settings.api_key:
            return {}  # the agent's key is the relay's, not chatsaver's
        return {k: v for k, v in agent_headers.items() if k in ("authorization", "x-api-key")}

    def upstream_headers(self, request: RelayRequest) -> dict[str, str]:
        headers = {
            k: v
            for k, v in request.headers.items()
            if k not in _HOP_HEADERS and k not in ("authorization", "x-api-key")
        }
        headers.update(self.auth(request.headers))
        headers[KEY_HEADER] = request.upstream_key
        return headers

    async def _pump(self, request: RelayRequest) -> None:
        """Pull the generation from chatsaver until it is complete, whatever happens to the link."""
        body = {**request.body, "stream": True, "stream_options": {"include_usage": True}}
        headers = self.upstream_headers(request)
        seen = 0  # chunks of the current generation already taken
        offset = None  # X-Chatsaver-Offset of the current generation
        lost = 0
        try:
            while True:
                request.connections += 1
                request.set_state(CONNECTING)
                try:
                    async with self.client.stream("POST", "/v1/chat/completions", json=body, headers=headers) as resp:
                        if resp.status_code >= 400:
                            text = (await resp.aread()).decode(errors="replace")
                            try:
                                detail = json.loads(text)
                            except json.JSONDecodeError:
                                detail = {"error": {"message": text[:2000], "type": "upstream"}}
                            if resp.status_code in (408, 429, 502, 503, 504):
                                raise GenerationFailed(f"HTTP {resp.status_code}: {text[:500]}")
                            raise Fatal(resp.status_code, detail)

                        request.session = resp.headers.get("x-chatsaver-session") or request.session
                        request.turn = resp.headers.get("x-chatsaver-turn") or request.turn
                        new_offset = resp.headers.get(OFFSET_HEADER)
                        if offset is not None and new_offset is not None and new_offset != offset and seen:
                            # the generation restarted while we were away: what we have is stale
                            request.emit({"_reset": "generation restarted while disconnected"})
                            seen = 0
                        offset = new_offset
                        if request.waiting_since is not None:
                            self.event(
                                "request_recovered",
                                request=request.id,
                                after=round(time.time() - request.waiting_since, 1),
                            )
                            request.waiting_since = None
                        lost = 0
                        self.set_health(True)
                        request.set_state(STREAMING)

                        index, finished = 0, False
                        async for line in resp.aiter_lines():
                            if not line.startswith("data:"):
                                continue  # keepalive comments: they only reset the read timeout
                            data = line[5:].strip()
                            if data == "[DONE]":
                                finished = True
                                break
                            payload = json.loads(data)
                            error = payload.get("error")
                            if error:
                                if isinstance(error, dict) and error.get("type") == "chatsaver_reset":
                                    raise Restarted(error.get("message"))
                                message = error.get("message") if isinstance(error, dict) else str(error)
                                raise GenerationFailed(message)
                            if index >= seen:
                                request.emit(payload)
                                seen += 1
                            index += 1
                        if not finished:
                            raise Lost("stream ended before the generation finished")
                    request.set_state(DONE)
                    return

                except Restarted as exc:
                    request.note_error(f"generation restarted: {exc}")
                    request.emit({"_reset": str(exc)})
                    seen, offset = 0, None
                    continue

                except GenerationFailed as exc:
                    request.failures += 1
                    request.note_error(f"generation failed: {exc}")
                    if request.failures > self.settings.max_failures:
                        request.error_status = 502
                        request.set_state(FAILED, str(exc))
                        self.event("request_failed", request=request.id, error=str(exc))
                        return
                    if seen:
                        request.emit({"_reset": str(exc)})
                    seen, offset = 0, None
                    await asyncio.sleep(min(self.retry_backoff * 2**request.failures, self.settings.retry_interval))

                except (httpx.TransportError, Lost, json.JSONDecodeError) as exc:
                    error = f"{type(exc).__name__}: {exc}"
                    request.note_error(error)
                    now = time.time()
                    if request.waiting_since is None:
                        request.waiting_since = now
                        self.event("request_waiting", request=request.id, error=error)
                    if isinstance(exc, httpx.ConnectError):
                        self.set_health(False, error)
                    if now - request.waiting_since > self.settings.max_wait:
                        request.error_status = 504
                        request.set_state(FAILED, f"chatsaver unreachable for {self.settings.max_wait:.0f}s: {error}")
                        self.event("request_failed", request=request.id, error=request.error)
                        return
                    request.reconnects += 1
                    request.set_state(WAITING, error)
                    lost += 1
                    await asyncio.sleep(min(self.retry_backoff * 2 ** min(lost - 1, 10), self.settings.retry_interval))

        except Fatal as exc:
            request.error_status, request.error_body = exc.status, exc.body
            request.set_state(FAILED, str(exc))
            self.event("request_rejected", request=request.id, status=exc.status)
        except asyncio.CancelledError:
            if not request.finished:
                if self._closing:
                    request.set_state(INTERRUPTED, "the relay shut down while the request was in flight")
                else:
                    request.set_state(CANCELLED, "cancelled")
        except Exception as exc:  # never leave a request in an active state
            request.error_status = 500
            request.set_state(FAILED, f"{type(exc).__name__}: {exc}")
        finally:
            request.save()

    # -- other endpoints -------------------------------------------------------------------
    async def send(self, method: str, path: str, headers: dict[str, str], content: bytes, params=None, wait=None):
        """Forward a request, retrying while chatsaver is unreachable (up to ``wait`` seconds)."""
        wait = self.settings.forward_wait if wait is None else wait
        deadline = time.monotonic() + wait
        attempt = 0
        while True:
            upstream = self.client.build_request(method, path, params=params, headers=headers, content=content)
            try:
                return await self.client.send(upstream, stream=True)
            except httpx.TransportError as exc:
                attempt += 1
                if time.monotonic() >= deadline:
                    raise
                if isinstance(exc, httpx.ConnectError):
                    self.set_health(False, f"{type(exc).__name__}: {exc}")
                delay = min(self.retry_backoff * 2 ** min(attempt - 1, 10), self.settings.retry_interval)
                await asyncio.sleep(max(0.0, min(delay, deadline - time.monotonic())))

    def status(self) -> dict:
        counts: dict[str, int] = {}
        for request in self.requests.values():
            counts[request.state] = counts.get(request.state, 0) + 1
        return {
            "upstream": self.settings.upstream_url,
            "health": self.health,
            "counts": counts,
            "active": [r.summary() for r in self.requests.values() if not r.finished],
            "auth": {"relay": bool(self.settings.api_key), "upstream": bool(self.settings.upstream_api_key)},
            "settings": {
                "max_wait": self.settings.max_wait,
                "dedup_window": self.settings.dedup_window,
                "relay_dir": self.settings.relay_dir,
            },
        }

    def list(self, limit: int = 100) -> list[dict]:
        live = [r.summary() for r in reversed(self.requests.values())]
        seen = {r["id"] for r in live}
        return (live + [r for r in self.history if r.get("id") not in seen])[:limit]

    def get(self, request_id: str) -> dict | None:
        request = self.requests.get(request_id)
        if request is not None:
            return request.to_json()
        return self.journal.load(request_id)
