"""FastAPI application factory."""

from contextlib import asynccontextmanager
from pathlib import Path

import httpx
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles

from chatsaver import __version__
from chatsaver.settings import Settings

from .models import Base, engine
from .routes import router

_BUNDLED_STATIC = Path(__file__).parent / "static"


def make_lifespan(settings: Settings, transport: httpx.AsyncBaseTransport | None):
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        import asyncio

        from chatsaver.backends import LLMServer, launch_command
        from chatsaver.engine import Engine
        from chatsaver.store import SessionStore

        store = SessionStore(settings.sessions_dir)
        llm, starting, ready = None, None, None

        if settings.launches_llm:
            llm = LLMServer(
                launch_command(settings),
                settings.upstream_url,
                settings.llm_log or str(Path(settings.sessions_dir) / "llm-server.log"),
                startup_timeout=settings.llm_startup_timeout,
                restart=settings.llm_restart,
                echo=settings.llm_echo,
            )
            # the model can take minutes to load: accept requests now, turns wait for `ready`
            starting = asyncio.create_task(llm.start())

            async def ready():
                await asyncio.wait_for(llm.ready.wait(), settings.llm_startup_timeout)

        app.state.settings = settings
        app.state.llm = llm
        app.state.engine = engine = Engine(store, settings, transport=transport, ready=ready)
        await engine.start()
        try:
            yield
        finally:
            await engine.close()
            if starting is not None:
                starting.cancel()
            if llm is not None:
                await llm.stop()

    return lifespan


def create_app(settings: Settings | None = None, transport: httpx.AsyncBaseTransport | None = None) -> FastAPI:
    """``transport`` replaces the HTTP transport to the LLM server (tests use a fake one)."""
    settings = settings or Settings.from_env()
    app = FastAPI(
        title="chatsaver",
        version=__version__,
        lifespan=make_lifespan(settings, transport),
    )

    Base.metadata.create_all(bind=engine)

    app.include_router(router)
    if settings.api_key:
        from chatsaver.auth import RequireKey

        app.add_middleware(RequireKey, key=settings.api_key)

    # ── Bundled UI static files ───────────────────────────────
    static_dir = _BUNDLED_STATIC
    index_html = static_dir / "index.html"

    if static_dir.is_dir() and index_html.is_file():
        app.mount(
            "/assets",
            StaticFiles(directory=str(static_dir / "assets")),
            name="static-assets",
        )

        @app.get("/favicon.ico")
        async def favicon():
            path = static_dir / "favicon.ico"
            if path.is_file():
                return FileResponse(str(path))
            raise HTTPException(status_code=404)

        @app.get("/{full_path:path}")
        async def serve_spa(full_path: str):
            if full_path.startswith(("api/",)):
                raise HTTPException(status_code=404)
            requested = static_dir / full_path
            if full_path and requested.is_file():
                return FileResponse(str(requested))
            return HTMLResponse(index_html.read_text())

    return app
