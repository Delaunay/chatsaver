"""On-disk session store: one folder per session, one folder per turn.

Everything needed to resume a conversation lives on disk, so the wrapper (or the
client) can die at any point and pick up where it left off::

    <root>/<session_id>/
        session.json              metadata (model, default params, created/updated)
        turns/<000001>/
            request.json          request_id, full prompt sent to the LLM, sampling params
            status.json           pending | running | done | failed | interrupted | cancelled
            chunks.jsonl          streamed deltas, append-only, one JSON object per line
            response.json         final assistant message, finish_reason, usage

A turn is self-contained: ``request.json`` holds the *whole* prompt that was sent
to the LLM, so the history of a session is "prompt of the last completed turn +
its answer". JSON files are written atomically (tmp file + rename); chunks are
appended and flushed line by line, so a crash loses at most a partial last line,
which readers skip.
"""

from __future__ import annotations

import json
import os
import re
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

PENDING = "pending"
RUNNING = "running"
DONE = "done"
FAILED = "failed"
INTERRUPTED = "interrupted"
CANCELLED = "cancelled"

ACTIVE_STATES = (PENDING, RUNNING)
FINAL_STATES = (DONE, FAILED, INTERRUPTED, CANCELLED)

_SAFE_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")


class StoreError(Exception):
    pass


class NotFound(StoreError):
    pass


def new_id() -> str:
    return uuid.uuid4().hex


def check_id(value: str) -> str:
    """Session ids become folder names: refuse anything that could escape the root."""
    if not _SAFE_ID.match(value):
        raise StoreError(f"invalid id: {value!r}")
    return value


def write_json(path: Path, data: Any) -> None:
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    with open(tmp, "w", encoding="utf-8") as fp:
        json.dump(data, fp, indent=2)
        fp.flush()
        os.fsync(fp.fileno())
    os.replace(tmp, path)


def read_json(path: Path, default: Any = None) -> Any:
    try:
        with open(path, encoding="utf-8") as fp:
            return json.load(fp)
    except FileNotFoundError:
        return default


def read_jsonl(path: Path, offset: int = 0) -> list[dict]:
    """Read the complete lines of ``path`` starting at line ``offset``."""
    items = []
    try:
        with open(path, encoding="utf-8") as fp:
            for i, line in enumerate(fp):
                if i < offset:
                    continue
                if not line.endswith("\n"):
                    break  # partial write from a crash
                try:
                    items.append(json.loads(line))
                except json.JSONDecodeError:
                    break
    except FileNotFoundError:
        pass
    return items


@dataclass
class Turn:
    session_id: str
    index: int
    path: Path

    @property
    def id(self) -> str:
        return f"{self.index:06d}"

    @property
    def request(self) -> dict:
        return read_json(self.path / "request.json", {})

    @property
    def status(self) -> dict:
        return read_json(self.path / "status.json", {"state": PENDING})

    @property
    def state(self) -> str:
        return self.status["state"]

    @property
    def response(self) -> dict | None:
        return read_json(self.path / "response.json")

    @property
    def chunks_path(self) -> Path:
        return self.path / "chunks.jsonl"

    def chunks(self, offset: int = 0) -> list[dict]:
        return read_jsonl(self.chunks_path, offset)

    def set_status(self, state: str, **extra) -> dict:
        status = {**self.status, "state": state, "updated": time.time(), **extra}
        write_json(self.path / "status.json", status)
        return status

    def set_response(self, response: dict) -> None:
        write_json(self.path / "response.json", response)

    def clear_response(self) -> None:
        """Forget the result of a previous attempt (the chunk log is kept, it is append-only)."""
        (self.path / "response.json").unlink(missing_ok=True)

    def summary(self) -> dict:
        request = self.request
        return {
            "session_id": self.session_id,
            "turn": self.index,
            "request_id": request.get("request_id"),
            "params": request.get("params"),
            "status": self.status,
            "response": self.response,
        }


@dataclass
class Session:
    id: str
    path: Path
    meta: dict = field(default_factory=dict)

    @property
    def turns_dir(self) -> Path:
        return self.path / "turns"

    def save(self) -> None:
        self.meta["updated"] = time.time()
        write_json(self.path / "session.json", self.meta)

    def turn(self, index: int) -> Turn:
        path = self.turns_dir / f"{index:06d}"
        if not path.is_dir():
            raise NotFound(f"turn {index} of session {self.id}")
        return Turn(self.id, index, path)

    def turns(self) -> list[Turn]:
        if not self.turns_dir.is_dir():
            return []
        out = []
        for p in sorted(self.turns_dir.iterdir()):
            if p.is_dir() and p.name.isdigit():
                out.append(Turn(self.id, int(p.name), p))
        return out

    def find_request(self, request_id: str) -> Turn | None:
        for turn in reversed(self.turns()):
            if turn.request.get("request_id") == request_id:
                return turn
        return None

    def last_completed(self) -> Turn | None:
        for turn in reversed(self.turns()):
            if turn.state == DONE:
                return turn
        return None

    def history(self) -> list[dict]:
        """The conversation so far: prompt of the last completed turn + its answer."""
        turn = self.last_completed()
        if turn is None:
            return list(self.meta.get("system", []))
        response = turn.response or {}
        messages = list(turn.request.get("messages", []))
        if response.get("message"):
            messages.append(response["message"])
        return messages

    def new_turn(self, request_id: str, messages: list[dict], params: dict, explicit_key: bool = False) -> Turn:
        self.turns_dir.mkdir(parents=True, exist_ok=True)
        existing = self.turns()
        index = existing[-1].index + 1 if existing else 1
        path = self.turns_dir / f"{index:06d}"
        path.mkdir()
        turn = Turn(self.id, index, path)
        write_json(
            path / "request.json",
            {
                "request_id": request_id,
                "explicit_key": explicit_key,
                "created": time.time(),
                "messages": messages,
                "params": params,
            },
        )
        turn.set_status(PENDING)
        self.save()
        return turn

    def summary(self) -> dict:
        turns = self.turns()
        return {
            "id": self.id,
            **self.meta,
            "turns": len(turns),
            "last_state": turns[-1].state if turns else None,
        }


class SessionStore:
    def __init__(self, root: str | os.PathLike):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)

    def create(
        self,
        session_id: str | None = None,
        model: str | None = None,
        params: dict | None = None,
        system: str | None = None,
        title: str | None = None,
        parent: dict | None = None,
    ) -> Session:
        session_id = check_id(session_id or new_id())
        path = self.root / session_id
        if path.exists():
            raise StoreError(f"session {session_id} already exists")
        path.mkdir(parents=True)
        now = time.time()
        meta = {
            "model": model,
            "params": params or {},
            "system": [{"role": "system", "content": system}] if system else [],
            "title": title,
            "parent": parent,
            "created": now,
        }
        session = Session(session_id, path, meta)
        session.save()
        return session

    def get(self, session_id: str) -> Session:
        path = self.root / check_id(session_id)
        meta = read_json(path / "session.json")
        if meta is None:
            raise NotFound(f"session {session_id}")
        return Session(session_id, path, meta)

    def get_or_create(self, session_id: str, **kwargs) -> Session:
        try:
            return self.get(session_id)
        except NotFound:
            return self.create(session_id, **kwargs)

    def list(self) -> list[Session]:
        sessions = []
        for p in self.root.iterdir():
            if (p / "session.json").is_file():
                sessions.append(Session(p.name, p, read_json(p / "session.json", {})))
        return sorted(sessions, key=lambda s: s.meta.get("updated", 0), reverse=True)

    def recover(self) -> list[Turn]:
        """Mark turns that were in flight when the process died as ``interrupted``."""
        recovered = []
        for session in self.list():
            for turn in session.turns():
                if turn.state in ACTIVE_STATES:
                    turn.set_status(INTERRUPTED, error="wrapper restarted while the turn was in flight")
                    recovered.append(turn)
        return recovered
