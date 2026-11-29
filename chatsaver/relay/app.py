"""HTTP side of the relay: the OpenAI API agents call, the monitoring API and the web UI.

=====================================  ==================================================
``POST /v1/chat/completions``          relayed, survives the link to chatsaver dropping
``/v1/*``                              forwarded (retried while chatsaver is unreachable)
``GET /relay/status``                  link health, requests in flight
``GET /relay/requests[?limit=]``       journal of requests (newest first)
``GET /relay/requests/{id}``           one request: prompt, answer, errors, reconnections
``POST /relay/requests/{id}/cancel``   stop a request (and its generation on chatsaver)
``GET /relay/events``                  link up/down, waiting/recovered/failed requests
``/upstream/*``                        chatsaver's own API (``/sessions``...), not retried
``GET /``                              web UI: chat, requests, connection
=====================================  ==================================================

Responses to chat completions carry ``X-Relay-Request: <id>``.
"""

from __future__ import annotations

import json
import time
from contextlib import asynccontextmanager
from pathlib import Path

import httpx
from fastapi import APIRouter, FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from starlette.background import BackgroundTask

from chatsaver import __version__
from chatsaver.aio import TICK, heartbeat

from .core import _HOP_HEADERS, DONE, Relay, RelayRequest, RelaySettings, has_content

STATIC = Path(__file__).parent / "static"
REQUEST_HEADER = "X-Relay-Request"

router = APIRouter()


def relay_of(request: Request) -> Relay:
    return request.app.state.relay


def _sse(payload: dict) -> str:
    return f"data: {json.dumps(payload)}\n\n"


def _error_payload(req: RelayRequest) -> dict:
    if isinstance(req.error_body, dict) and "error" in req.error_body:
        return req.error_body
    return {"error": {"message": req.error or req.state, "type": f"relay_{req.state}", "relay_request": req.id}}


def _role_only(payload: dict) -> bool:
    choices = payload.get("choices") or []
    return bool(choices) and not has_content(payload) and not any(c.get("finish_reason") for c in choices)


async def agent_stream(relay: Relay, req: RelayRequest, include_usage: bool):
    """The request's chunks for one agent connection, each once, with keepalives while waiting."""
    req.followers += 1
    sent_role = sent_content = False
    try:
        async for item in heartbeat(req.follow(req.resume_point()), relay.settings.keepalive):
            if item is TICK:
                yield ": keepalive\n\n"
                continue
            if "_reset" in item:
                if sent_content:
                    # tokens already shown cannot be taken back: the agent must retry, and its
                    # retry (same request) reattaches to the restarted generation
                    message = f"generation restarted ({item['_reset']}), retry the request"
                    yield _sse({"error": {"message": message, "type": "chatsaver_reset"}})
                    return
                continue
            if item.get("usage") and not item.get("choices") and not include_usage:
                continue
            if _role_only(item):
                if sent_role:
                    continue
                sent_role = True
            sent_content = sent_content or has_content(item)
            yield _sse(item)
        if req.state == DONE:
            yield "data: [DONE]\n\n"
        else:
            yield _sse(_error_payload(req))
    finally:
        req.followers -= 1


@router.post("/v1/chat/completions")
async def chat_completions(request: Request):
    relay = relay_of(request)
    raw = await request.body()
    try:
        body = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise HTTPException(400, "invalid JSON body") from exc
    if not isinstance(body, dict) or not isinstance(body.get("messages"), list):
        raise HTTPException(400, "messages is required")
    if (body.get("n") or 1) > 1:
        return await forward(request, "/v1/chat/completions", raw)  # several choices: not relayed

    stream = bool(body.pop("stream", False))
    include_usage = bool((body.pop("stream_options", None) or {}).get("include_usage"))
    headers = {k.lower(): v for k, v in request.headers.items()}
    req = relay.submit(body, headers)

    def response_headers():
        out = {REQUEST_HEADER: req.id}
        if req.session:
            out["X-Chatsaver-Session"] = req.session
        if req.turn:
            out["X-Chatsaver-Turn"] = req.turn
        return out

    if stream:
        # give chatsaver a moment, so a refused request (bad key...) gets its real status code;
        # after that the stream starts (200) and the agent is kept waiting with keepalives
        deadline = time.monotonic() + relay.settings.first_byte_wait
        while not req.chunks and not req.finished and (left := deadline - time.monotonic()) > 0:
            await req.wait(0, left)
        if req.finished and req.state != DONE and not req.chunks:
            return JSONResponse(_error_payload(req), status_code=req.error_status or 502, headers=response_headers())
        return StreamingResponse(
            agent_stream(relay, req, include_usage),
            media_type="text/event-stream",
            headers={**response_headers(), "Cache-Control": "no-cache"},
        )

    req.followers += 1
    try:
        await req.done()
    finally:
        req.followers -= 1
    if req.state != DONE:
        return JSONResponse(_error_payload(req), status_code=req.error_status or 502, headers=response_headers())
    result = req.result()
    model = next((c.get("model") for c in req.chunks if c.get("model")), None) or body.get("model") or "unknown"
    return JSONResponse(
        {
            "id": req.completion_id(),
            "object": "chat.completion",
            "created": int(req.created),
            "model": model,
            "choices": [{"index": 0, "message": result["message"], "finish_reason": result.get("finish_reason")}],
            "usage": result.get("usage"),
        },
        headers=response_headers(),
    )


async def forward(request: Request, path: str, content: bytes | None = None, wait: float | None = None):
    relay = relay_of(request)
    lowered = {k.lower(): v for k, v in request.headers.items()}
    headers = {k: v for k, v in lowered.items() if k not in _HOP_HEADERS and k not in ("authorization", "x-api-key")}
    headers.update(relay.auth(lowered))
    try:
        response = await relay.send(
            request.method,
            path,
            headers,
            content if content is not None else await request.body(),
            params=request.query_params,
            wait=wait,
        )
    except httpx.HTTPError as exc:
        message = f"chatsaver unreachable ({relay.settings.upstream_url}): {type(exc).__name__}: {exc}"
        return JSONResponse({"error": {"message": message, "type": "relay_upstream"}}, 502)

    async def body():
        if response.is_stream_consumed:
            yield response.content
        else:
            async for piece in response.aiter_raw():
                yield piece

    return StreamingResponse(
        body(),
        status_code=response.status_code,
        headers={k: v for k, v in response.headers.items() if k.lower() not in _HOP_HEADERS},
        background=BackgroundTask(response.aclose),
    )


@router.api_route("/v1/{path:path}", methods=["GET", "POST", "PUT", "PATCH", "DELETE"])
async def passthrough(request: Request, path: str):
    return await forward(request, f"/v1/{path}")


@router.api_route("/upstream/{path:path}", methods=["GET", "POST"])
async def upstream_api(request: Request, path: str):
    return await forward(request, f"/{path}", wait=0)


@router.get("/health")
async def health():
    return {"status": "ok", "role": "relay"}


@router.get("/relay/status")
async def status(request: Request):
    return {**relay_of(request).status(), "version": __version__}


@router.get("/relay/requests")
async def list_requests(request: Request, limit: int = 100):
    return relay_of(request).list(limit)


@router.get("/relay/requests/{request_id}")
async def get_request(request: Request, request_id: str):
    record = relay_of(request).get(request_id)
    if record is None:
        raise HTTPException(404, f"no request {request_id}")
    return record


@router.post("/relay/requests/{request_id}/cancel")
async def cancel_request(request: Request, request_id: str):
    relay = relay_of(request)
    req = relay.find(request_id)
    if req is None:
        raise HTTPException(404, f"no request {request_id} in flight")
    return {"cancelled": await relay.cancel(req), "state": req.state}


@router.get("/relay/events")
async def events(request: Request, limit: int = 200):
    return relay_of(request).journal.events(limit)


@router.post("/relay/check")
async def check(request: Request):
    """Check chatsaver's health now (e.g. right after reopening the tunnel)."""
    relay = relay_of(request)
    await relay.check_health()
    return relay.health


@router.get("/")
async def ui():
    return FileResponse(STATIC / "index.html")


def create_relay_app(settings: RelaySettings | None = None, transport: httpx.AsyncBaseTransport | None = None):
    settings = settings or RelaySettings()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        relay = Relay(settings, transport=transport)
        app.state.relay = relay
        await relay.start(watch_health=settings.health_interval > 0)
        try:
            yield
        finally:
            await relay.close()

    app = FastAPI(title="chatsaver relay", version=__version__, lifespan=lifespan)
    app.include_router(router)
    if settings.api_key:
        from chatsaver.auth import RequireKey

        app.add_middleware(RequireKey, key=settings.api_key, public=("/health", "/"))
    return app
