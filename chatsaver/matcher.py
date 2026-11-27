"""Recognise which session an OpenAI request belongs to, from its messages alone.

OpenAI clients are stateless: every call resends the whole conversation. A call whose
messages start with a conversation chatsaver already saved (its prompt + the answer)
is the next turn of that session. No header or client change is needed.

Messages are hashed as a chain (``h_i = sha256(h_{i-1} + message_i)``) so every
prefix of a request is looked up in O(len(messages)). Before hashing, messages
are normalised to the fields a client is expected to send back unchanged (role,
content, tool calls, tool_call_id, name). Reasoning and ``null`` fields are dropped,
because clients routinely leave them out.
"""

from __future__ import annotations

import hashlib
import json
import time


def _content(content) -> str:
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    return json.dumps(content, sort_keys=True)  # multimodal parts


def normalize(message: dict) -> dict:
    out = {"role": message.get("role"), "content": _content(message.get("content"))}
    if message.get("tool_calls"):
        out["tool_calls"] = [
            {
                "id": call.get("id"),
                "name": (call.get("function") or {}).get("name"),
                "arguments": (call.get("function") or {}).get("arguments"),
            }
            for call in message["tool_calls"]
        ]
    for key in ("tool_call_id", "name"):
        if message.get(key):
            out[key] = message[key]
    return out


def chain(messages: list[dict]) -> list[str]:
    """``chain(m)[i]`` is the hash of ``m[: i + 1]``."""
    hashes, h = [], b""
    for message in messages:
        digest = hashlib.sha256(h + json.dumps(normalize(message), sort_keys=True).encode())
        h = digest.digest()
        hashes.append(digest.hexdigest())
    return hashes


def request_key(messages: list[dict], params: dict) -> str:
    """Identity of a request: same conversation + same sampling params."""
    last = chain(messages)[-1] if messages else ""
    params = {k: v for k, v in params.items() if k not in ("stream", "stream_options", "user")}
    return hashlib.sha256((last + json.dumps(params, sort_keys=True, default=str)).encode()).hexdigest()


class ConversationIndex:
    def __init__(self):
        self.histories: dict[str, tuple[str, int]] = {}  # hash of prompt+answer -> (session, turn)
        self.requests: dict[str, tuple[str, int]] = {}  # request key -> (session, turn)

    def add_history(self, session_id: str, turn: int, messages: list[dict]) -> None:
        if messages:
            self.histories[chain(messages)[-1]] = (session_id, turn)

    def add_request(self, key: str, session_id: str, turn: int) -> None:
        self.requests[key] = (session_id, turn)

    def find_request(self, key: str) -> tuple[str, int] | None:
        return self.requests.get(key)

    def match(self, messages: list[dict]) -> tuple[str, int, int] | None:
        """Longest saved conversation that ``messages`` extends: ``(session, turn, length)``."""
        hashes = chain(messages)
        # the last message is the new one, a full match would mean nothing new was said
        for i in range(len(hashes) - 2, -1, -1):
            hit = self.histories.get(hashes[i])
            if hit is not None:
                return hit[0], hit[1], i + 1
        return None

    def build(self, store, window: float) -> None:
        """Rebuild the index from the session folders (startup)."""
        from .store import DONE

        now = time.time()
        for session in store.list():
            for turn in session.turns():
                request = turn.request
                status = turn.status
                if status["state"] == DONE:
                    response = turn.response or {}
                    if response.get("message"):
                        self.add_history(session.id, turn.index, request.get("messages", []) + [response["message"]])
                recent = now - status.get("updated", 0) <= window
                if request.get("request_id") and (recent or request.get("explicit_key")):
                    self.add_request(request["request_id"], session.id, turn.index)
