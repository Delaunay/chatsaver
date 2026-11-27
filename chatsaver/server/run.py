"""Server runtime used by ``chatsaver serve`` (the only entry point).

``entry`` is the ASGI factory uvicorn imports by name (needed for ``--reload``);
configuration comes from the ``CHATSAVER_*`` environment set by the CLI.
"""

import os


class _StripApiPrefix:
    """ASGI middleware that strips the /api prefix for production single-process mode."""

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] in ("http", "websocket"):
            path = scope.get("path", "")
            if path.startswith("/api"):
                scope = dict(scope)
                scope["path"] = path[4:] or "/"
        await self.app(scope, receive, send)


def entry():
    """ASGI factory (``uvicorn --factory chatsaver.server.run:entry``)."""
    from .app import create_app

    return _StripApiPrefix(create_app())


def main(host: str | None = None, port: int | None = None, reload: bool = False) -> int:
    import uvicorn

    host = host or os.getenv("HOST", "0.0.0.0")
    port = port or int(os.getenv("PORT", "8000"))

    print(f"Starting chatsaver on http://localhost:{port} (host={host}, reload={reload})")

    try:
        uvicorn.run(
            "chatsaver.server.run:entry",
            factory=True,
            host=host,
            port=port,
            reload=reload,
        )
    except KeyboardInterrupt:
        print("\nServer stopped")
    return 0
