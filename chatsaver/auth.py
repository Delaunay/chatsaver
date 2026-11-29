"""Optional API-key authentication, shared by ``chatsaver serve`` and ``chatsaver relay``.

Clients send the key the way OpenAI clients do (``Authorization: Bearer <key>``) or as
``X-Api-Key: <key>``. With no key configured, everything is open (the default, for a
server bound to localhost behind an SSH tunnel).
"""

from __future__ import annotations

import hmac
import json

DEFAULT_PUBLIC = ("/health", "/version", "/", "/favicon.ico", "/assets/")


def request_key(headers: dict[str, str]) -> str | None:
    """The key a request carries (``headers`` with lowercase names)."""
    auth = headers.get("authorization", "")
    if auth.lower().startswith("bearer "):
        return auth[7:].strip()
    return headers.get("x-api-key") or None


def key_matches(given: str | None, expected: str) -> bool:
    return given is not None and hmac.compare_digest(given.encode(), expected.encode())


def is_public(path: str, public: tuple[str, ...]) -> bool:
    return any(path.startswith(p) if p.endswith("/") and p != "/" else path == p for p in public)


class RequireKey:
    """ASGI middleware: 401 for every HTTP request without the key, except ``public`` paths.

    A ``public`` entry ending with ``/`` is a prefix (``/assets/``), any other is an exact path.
    """

    def __init__(self, app, key: str, public: tuple[str, ...] = DEFAULT_PUBLIC):
        self.app = app
        self.key = key
        self.public = public

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http" or not self.key or is_public(scope.get("path", ""), self.public):
            return await self.app(scope, receive, send)
        headers = {k.decode("latin-1").lower(): v.decode("latin-1") for k, v in scope.get("headers", [])}
        if scope.get("method") == "OPTIONS" or key_matches(request_key(headers), self.key):
            return await self.app(scope, receive, send)
        body = json.dumps(
            {
                "error": {
                    "message": "missing or wrong API key",
                    "type": "invalid_request_error",
                    "code": "invalid_api_key",
                }
            }
        ).encode()
        await send(
            {
                "type": "http.response.start",
                "status": 401,
                "headers": [(b"content-type", b"application/json"), (b"www-authenticate", b"Bearer")],
            }
        )
        await send({"type": "http.response.body", "body": body})
