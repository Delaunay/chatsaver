"""chatsaver client: the OpenAI SDK client, plus sessions and resumable streams.

:class:`Client` *is* an ``openai.OpenAI`` (``AsyncClient`` an ``openai.AsyncOpenAI``):
everything you do with the OpenAI client works unchanged. On top of it:

- every chat completion carries an ``Idempotency-Key``: when the connection drops,
  the request is resent with the same key, chatsaver reattaches it to the generation in
  progress, and a stream continues from the chunk it stopped at (nothing is generated
  twice, nothing is yielded twice);
- ``client.session(id)`` returns a :class:`ChatSession`, pinned to one chatsaver session,
  that keeps the conversation and has conversation methods::

    import chatsaver.client

    session = chatsaver.client.session("my-agent")      # created, or resumed with its history
    print(session.send("Hello!"))                         # -> "Hi! ..."
    for text in session.stream("Tell me more"):
        print(text, end="", flush=True)
    session.messages                                      # the whole conversation

    session.chat.completions.create(...)                  # raw OpenAI calls, recorded in the session

- ``client.chatsaver`` exposes the session store (list / inspect sessions and turns).
"""

from __future__ import annotations

import asyncio
import os
import time
import uuid
from collections.abc import AsyncIterator, Callable, Iterator
from functools import cached_property
from typing import Any

import httpx2
import openai
from openai.resources.chat import AsyncChat, Chat
from openai.resources.chat.completions import AsyncCompletions, Completions

SESSION_HEADER = "X-Chatsaver-Session"
KEY_HEADER = "Idempotency-Key"
DEFAULT_URL = "http://localhost:8000/v1"

_CONNECTION_ERRORS = (openai.APIConnectionError, openai.APITimeoutError, httpx2.TransportError)


class StreamCut(Exception):
    """The stream ended before the generation did (proxy / connection closed it)."""


class GenerationRestarted(Exception):
    """The server restarted the generation (LLM crash/stall): already yielded text is invalid."""


def is_reset(exc: Exception) -> bool:
    body = getattr(exc, "body", None)
    return isinstance(body, dict) and body.get("type") == "chatsaver_reset"


def _with_key(kwargs: dict) -> dict:
    headers = dict(kwargs.get("extra_headers") or {})
    headers.setdefault(KEY_HEADER, uuid.uuid4().hex)
    return {**kwargs, "extra_headers": headers}


def _root_url(base_url) -> str:
    url = str(base_url).rstrip("/")
    return url[: -len("/v1")] if url.endswith("/v1") else url


class _Resume:
    """Reconnection policy + bookkeeping shared by the sync and async streams."""

    def __init__(self, client):
        self.client = client
        self.seen = 0  # chunks already given to the caller
        self.completion_id = None
        self.failures = 0

    def accept(self, index: int, chunk) -> bool:
        """``index``-th chunk of the current connection: yield it unless it is a replay."""
        if index < self.seen:
            return False
        if self.completion_id is None:
            self.completion_id = chunk.id
        elif chunk.id != self.completion_id:
            raise GenerationRestarted("the server answered with a different generation")
        self.seen += 1
        self.failures = 0
        return True

    def failed(self, exc: Exception) -> float:
        """Returns the delay before reconnecting, or re-raises when out of retries."""
        if is_reset(exc):
            raise GenerationRestarted(str(exc)) from exc
        self.failures += 1
        if self.failures > self.client.resume_retries:
            raise exc
        if self.client.on_reconnect is not None:
            self.client.on_reconnect(exc, self.failures)
        return min(self.client.resume_backoff * 2 ** min(self.failures - 1, 10), 30.0)


def _resumable(exc: Exception) -> bool:
    """Lost connection, server error, or generation restart: reconnect with the same key."""
    if isinstance(exc, (*_CONNECTION_ERRORS, StreamCut)):
        return True
    if isinstance(exc, openai.APIStatusError):
        return exc.status_code >= 500
    return isinstance(exc, openai.APIError) and is_reset(exc)


def _finished(chunk) -> bool:
    return bool(chunk.choices) and chunk.choices[0].finish_reason is not None


class ResumableStream:
    """Iterates like ``openai.Stream``; reconnects and skips already-yielded chunks."""

    def __init__(self, client, open_stream: Callable[[], Any]):
        self._open = open_stream
        self._resume = _Resume(client)
        self._stream = None
        self._iterator = self._iterate()

    def _iterate(self):
        while True:
            try:
                self._stream = self._open()
                finished = False
                for index, chunk in enumerate(self._stream):
                    finished = finished or _finished(chunk)
                    if self._resume.accept(index, chunk):
                        yield chunk
                if finished:
                    return
                raise StreamCut("stream closed before the generation finished")
            except Exception as exc:
                if not _resumable(exc):
                    raise
                delay = self._resume.failed(exc)
            finally:
                self.close()
            time.sleep(delay)

    def __iter__(self) -> Iterator:
        return self._iterator

    def __next__(self):
        return next(self._iterator)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def close(self):
        if self._stream is not None:
            self._stream.close()
            self._stream = None


class AsyncResumableStream:
    def __init__(self, client, open_stream):
        self._open = open_stream
        self._resume = _Resume(client)
        self._stream = None
        self._iterator = self._iterate()

    async def _iterate(self):
        while True:
            try:
                self._stream = await self._open()
                finished, index = False, 0
                async for chunk in self._stream:
                    finished = finished or _finished(chunk)
                    if self._resume.accept(index, chunk):
                        yield chunk
                    index += 1
                if finished:
                    return
                raise StreamCut("stream closed before the generation finished")
            except Exception as exc:
                if not _resumable(exc):
                    raise
                delay = self._resume.failed(exc)
            finally:
                await self.close()
            await asyncio.sleep(delay)

    def __aiter__(self) -> AsyncIterator:
        return self._iterator

    async def __anext__(self):
        return await self._iterator.__anext__()

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        await self.close()

    async def close(self):
        if self._stream is not None:
            await self._stream.close()
            self._stream = None


class ResumableCompletions(Completions):
    def create(self, *args, **kwargs):
        kwargs = _with_key(kwargs)
        parent = super().create
        if kwargs.get("stream"):
            return ResumableStream(self._client, lambda: parent(*args, **kwargs))
        resume = _Resume(self._client)
        while True:
            try:
                return parent(*args, **kwargs)
            except _CONNECTION_ERRORS as exc:
                time.sleep(resume.failed(exc))


class AsyncResumableCompletions(AsyncCompletions):
    async def create(self, *args, **kwargs):
        kwargs = _with_key(kwargs)
        parent = super().create
        if kwargs.get("stream"):
            return AsyncResumableStream(self._client, lambda: parent(*args, **kwargs))
        resume = _Resume(self._client)
        while True:
            try:
                return await parent(*args, **kwargs)
            except _CONNECTION_ERRORS as exc:
                await asyncio.sleep(resume.failed(exc))


class ResumableChat(Chat):
    @cached_property
    def completions(self) -> ResumableCompletions:
        return ResumableCompletions(self._client)


class AsyncResumableChat(AsyncChat):
    @cached_property
    def completions(self) -> AsyncResumableCompletions:
        return AsyncResumableCompletions(self._client)


class _ChatsaverMixin:
    """Constructor and helpers shared by the sync and async clients."""

    def _setup(self, kwargs: dict, session: str | None, resume_retries, resume_backoff, on_reconnect) -> dict:
        kwargs["base_url"] = kwargs.get("base_url") or os.environ.get("CHATSAVER_URL") or DEFAULT_URL
        kwargs["api_key"] = (
            kwargs.get("api_key")
            or os.environ.get("CHATSAVER_API_KEY")
            or os.environ.get("OPENAI_API_KEY")
            or "chatsaver"
        )
        headers = dict(kwargs.get("default_headers") or {})
        if session:
            headers[SESSION_HEADER] = session
        kwargs["default_headers"] = headers
        self.session_id = headers.get(SESSION_HEADER)
        self.resume_retries = resume_retries
        self.resume_backoff = resume_backoff
        self.on_reconnect = on_reconnect
        return kwargs

    def copy(self, **kwargs):
        new = super().copy(**kwargs)
        new.resume_retries = self.resume_retries
        new.resume_backoff = self.resume_backoff
        new.on_reconnect = self.on_reconnect
        return new

    with_options = copy

    def _pinned(self, session_id: str | None):
        return self.with_options(default_headers={SESSION_HEADER: session_id or uuid.uuid4().hex})

    @property
    def root_url(self) -> str:
        return _root_url(self.base_url)


class Client(_ChatsaverMixin, openai.OpenAI):
    """``openai.OpenAI`` pointed at chatsaver (``$CHATSAVER_URL``, default localhost:8000/v1)."""

    def __init__(
        self,
        *,
        session: str | None = None,
        resume_retries: int = 100,
        resume_backoff: float = 1.0,
        on_reconnect: Callable[[Exception, int], None] | None = None,
        **kwargs,
    ):
        super().__init__(**self._setup(kwargs, session, resume_retries, resume_backoff, on_reconnect))

    @cached_property
    def chat(self) -> ResumableChat:
        return ResumableChat(self)

    @cached_property
    def chatsaver(self) -> SessionsAPI:
        return SessionsAPI(self)

    def session(self, session_id: str | None = None, system: str | None = None, model: str | None = None):
        """A conversation pinned to one session (new id when not given; resumed when it exists)."""
        return ChatSession(self._pinned(session_id), system=system, model=model)


class AsyncClient(_ChatsaverMixin, openai.AsyncOpenAI):
    """``openai.AsyncOpenAI`` pointed at chatsaver."""

    def __init__(
        self,
        *,
        session: str | None = None,
        resume_retries: int = 100,
        resume_backoff: float = 1.0,
        on_reconnect: Callable[[Exception, int], None] | None = None,
        **kwargs,
    ):
        super().__init__(**self._setup(kwargs, session, resume_retries, resume_backoff, on_reconnect))

    @cached_property
    def chat(self) -> AsyncResumableChat:
        return AsyncResumableChat(self)

    @cached_property
    def chatsaver(self) -> AsyncSessionsAPI:
        return AsyncSessionsAPI(self)

    async def session(self, session_id: str | None = None, system: str | None = None, model: str | None = None):
        session = AsyncChatSession(self._pinned(session_id), system=system, model=model)
        await session.load()
        return session


class SessionsAPI:
    """chatsaver's own endpoints (session store)."""

    def __init__(self, client: Client):
        self._client = client

    def _get(self, path: str, **kwargs):
        return self._client.get(self._client.root_url + path, cast_to=object, **kwargs)

    def _post(self, path: str, body: dict | None = None):
        return self._client.post(self._client.root_url + path, body=body or {}, cast_to=object)

    def list(self) -> list[dict]:
        return self._get("/sessions")

    def get(self, session_id: str) -> dict:
        return self._get(f"/sessions/{session_id}")

    def messages(self, session_id: str) -> list[dict]:
        return self._get(f"/sessions/{session_id}/messages")

    def turn(self, session_id: str, turn: int) -> dict:
        return self._get(f"/sessions/{session_id}/turns/{turn}")

    def retry(self, session_id: str, turn: int, continue_partial: bool = False) -> dict:
        return self._post(f"/sessions/{session_id}/turns/{turn}/retry", {"continue_partial": continue_partial})

    def cancel(self, session_id: str, turn: int) -> dict:
        return self._post(f"/sessions/{session_id}/turns/{turn}/cancel")


class AsyncSessionsAPI(SessionsAPI):
    async def list(self) -> list[dict]:
        return await self._get("/sessions")

    async def get(self, session_id: str) -> dict:
        return await self._get(f"/sessions/{session_id}")

    async def messages(self, session_id: str) -> list[dict]:
        return await self._get(f"/sessions/{session_id}/messages")

    async def turn(self, session_id: str, turn: int) -> dict:
        return await self._get(f"/sessions/{session_id}/turns/{turn}")

    async def retry(self, session_id: str, turn: int, continue_partial: bool = False) -> dict:
        return await self._post(f"/sessions/{session_id}/turns/{turn}/retry", {"continue_partial": continue_partial})

    async def cancel(self, session_id: str, turn: int) -> dict:
        return await self._post(f"/sessions/{session_id}/turns/{turn}/cancel")


def _message_dict(message) -> dict:
    data = message.model_dump(exclude_none=True) if hasattr(message, "model_dump") else dict(message)
    return {k: v for k, v in data.items() if v not in ([], None) or k == "content"}


class _Conversation:
    def __init__(self, client, system: str | None, model: str | None):
        self.client = client  # pinned to the session: raw calls via session.chat... are recorded in it
        self.id: str = client.session_id
        self.model = model
        self.messages: list[dict] = []
        self._system = system
        self.last_response = None

    @property
    def chat(self):
        return self.client.chat

    def _start(self, history: list[dict]) -> None:
        self.messages = list(history)
        if not self.messages and self._system:
            self.messages = [{"role": "system", "content": self._system}]

    def _user(self, content) -> list[dict]:
        if isinstance(content, (list, tuple)):
            return list(content)  # already messages (e.g. tool results)
        if isinstance(content, dict):
            return [content]
        return [{"role": "user", "content": content}]

    def _params(self, params: dict) -> dict:
        if self.model and "model" not in params:
            params = {**params, "model": self.model}
        return params


class ChatSession(_Conversation):
    """A conversation pinned to one chatsaver session; keeps and resends its history."""

    def __init__(self, client: Client, system: str | None = None, model: str | None = None):
        super().__init__(client, system, model)
        self.load()

    def load(self) -> list[dict]:
        """(Re)load the conversation from the server."""
        try:
            history = self.client.chatsaver.messages(self.id)
        except openai.NotFoundError:
            history = []
        self._start(history)
        return self.messages

    def _model(self, params: dict) -> dict:
        params = self._params(params)
        if "model" not in params:
            self.model = self.client.models.list().data[0].id
            params["model"] = self.model
        return params

    def send(self, content, **params) -> str:
        """Add a user message (or a list of messages), return the answer's text."""
        new = self._user(content)
        response = self.client.chat.completions.create(messages=self.messages + new, **self._model(params))
        message = response.choices[0].message
        self.messages += new + [_message_dict(message)]
        self.last_response = response
        return message.content

    def stream(self, content, **params) -> Iterator[str]:
        """Like :meth:`send`, yielding the answer's text as it is generated."""
        new = self._user(content)
        stream = self.client.chat.completions.create(messages=self.messages + new, stream=True, **self._model(params))
        parts = []
        for chunk in stream:
            if chunk.choices and chunk.choices[0].delta.content:
                parts.append(chunk.choices[0].delta.content)
                yield chunk.choices[0].delta.content
        message = {"role": "assistant", "content": "".join(parts)}
        self.messages += new + [message]
        self.last_response = message

    def info(self) -> dict:
        return self.client.chatsaver.get(self.id)


class AsyncChatSession(_Conversation):
    async def load(self) -> list[dict]:
        try:
            history = await self.client.chatsaver.messages(self.id)
        except openai.NotFoundError:
            history = []
        self._start(history)
        return self.messages

    async def _model(self, params: dict) -> dict:
        params = self._params(params)
        if "model" not in params:
            self.model = (await self.client.models.list()).data[0].id
            params["model"] = self.model
        return params

    async def send(self, content, **params) -> str:
        new = self._user(content)
        params = await self._model(params)
        response = await self.client.chat.completions.create(messages=self.messages + new, **params)
        message = response.choices[0].message
        self.messages += new + [_message_dict(message)]
        self.last_response = response
        return message.content

    async def stream(self, content, **params) -> AsyncIterator[str]:
        new = self._user(content)
        params = await self._model(params)
        stream = await self.client.chat.completions.create(messages=self.messages + new, stream=True, **params)
        parts = []
        async for chunk in stream:
            if chunk.choices and chunk.choices[0].delta.content:
                parts.append(chunk.choices[0].delta.content)
                yield chunk.choices[0].delta.content
        message = {"role": "assistant", "content": "".join(parts)}
        self.messages += new + [message]
        self.last_response = message

    async def info(self) -> dict:
        return await self.client.chatsaver.get(self.id)


def session(session_id: str | None = None, system: str | None = None, model: str | None = None, **client_kwargs):
    """Shortcut: ``chatsaver.client.session("id")`` == ``Client(**client_kwargs).session("id")``."""
    return Client(**client_kwargs).session(session_id, system=system, model=model)
