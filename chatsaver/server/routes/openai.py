"""OpenAI-compatible API: point an unmodified client at chatsaver instead of the LLM server.

``POST /v1/chat/completions`` is recorded and made resumable; every other ``/v1/*``
endpoint (models, completions, embeddings, ...) is forwarded to the LLM server as is.

Nothing is required from the client:

- the session is recognised from the messages (see :mod:`chatsaver.matcher`);
- a client that times out / loses the connection and resends the same request is
  reattached to the generation in progress (or gets the saved answer), it does not
  start a new one;
- if the generation has to restart (LLM server crash/stall), the stream ends with an
  error; the client's own retry then reattaches to the restarted generation.

Optional, for clients that want control:

- ``X-Chatsaver-Session: <id>`` header, or ``"chatsaver_session": "<id>"`` in the body
  (OpenAI SDK: ``extra_body``): record into that session (created on first use), the
  matcher is bypassed. Use a fresh id to force a new session.
- ``Idempotency-Key`` / ``X-Request-Id``: explicit request identity.

Responses carry ``X-Chatsaver-Session`` and ``X-Chatsaver-Turn``; streams also carry
``X-Chatsaver-Offset`` (changes when the generation restarted) and send ``: keepalive``
SSE comments while no token arrives.
"""

from __future__ import annotations

import json
import time

import httpx
from fastapi import APIRouter, Header, HTTPException, Request
from fastapi.responses import JSONResponse, StreamingResponse
from starlette.background import BackgroundTask

from chatsaver.aio import TICK, heartbeat
from chatsaver.store import DONE, StoreError

from .sessions import engine

router = APIRouter()

SESSION_HEADER = "X-Chatsaver-Session"
SESSION_FIELD = "chatsaver_session"
OFFSET_HEADER = "X-Chatsaver-Offset"
KEEPALIVE = 15.0  # seconds without a token before an SSE comment is sent

# hop-by-hop headers, and headers httpx/starlette recompute
_SKIP_HEADERS = {"host", "content-length", "connection", "keep-alive", "transfer-encoding", "content-encoding"}


def _completion_id(turn) -> str:
    return f"chatcmpl-{turn.session_id}-{turn.index}"


@router.post("/v1/chat/completions")
async def chat_completions(
    request: Request,
    x_chatsaver_session: str | None = Header(default=None),
    idempotency_key: str | None = Header(default=None),
    x_request_id: str | None = Header(default=None),
):
    eng = engine(request)
    raw = await request.body()
    try:
        body = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise HTTPException(400, "invalid JSON body") from exc
    if not isinstance(body, dict) or not isinstance(body.get("messages"), list):
        raise HTTPException(400, "messages is required")
    if (body.get("n") or 1) > 1:
        return await _forward(request, "/v1/chat/completions", raw)  # several choices: not recorded

    # explicit session selection, bypasses the matcher: header, or body field (``extra_body``)
    session_id = x_chatsaver_session or body.pop(SESSION_FIELD, None)
    messages = body.pop("messages")
    stream = bool(body.pop("stream", False))
    include_usage = bool((body.pop("stream_options", None) or {}).get("include_usage"))

    try:
        turn = eng.submit_openai(messages, body, session_id, idempotency_key or x_request_id)
    except StoreError as exc:
        raise HTTPException(400, str(exc)) from exc

    headers = {SESSION_HEADER: turn.session_id, "X-Chatsaver-Turn": str(turn.index)}
    model = turn.request.get("params", {}).get("model") or eng.settings.model or "unknown"

    if stream:
        # where the replay starts (event index after the last restart): a client that reconnects and
        # sees a different offset knows the generation restarted while it was away
        start = eng.resume_point(turn)
        headers[OFFSET_HEADER] = str(start)
        return StreamingResponse(
            _openai_stream(eng, turn, model, include_usage, start),
            media_type="text/event-stream",
            headers={**headers, "Cache-Control": "no-cache"},
        )

    await eng.wait(turn)
    status = turn.status
    if status["state"] != DONE:
        return JSONResponse(
            {"error": {"message": status.get("error") or status["state"], "type": status["state"]}},
            status_code=502,
            headers=headers,
        )
    result = turn.response
    return JSONResponse(
        {
            "id": _completion_id(turn),
            "object": "chat.completion",
            "created": int(time.time()),
            "model": model,
            "choices": [{"index": 0, "message": result["message"], "finish_reason": result.get("finish_reason")}],
            "usage": result.get("usage"),
        },
        headers=headers,
    )


async def _openai_stream(eng, turn, model, include_usage, start=None):
    cid = _completion_id(turn)
    created = int(time.time())

    def chunk(delta=None, finish_reason=None, usage=None, logprobs=None):
        choice = {"index": 0, "delta": delta or {}, "finish_reason": finish_reason}
        if logprobs is not None:
            choice["logprobs"] = logprobs
        payload = {
            "id": cid,
            "object": "chat.completion.chunk",
            "created": created,
            "model": model,
            "choices": [] if usage else [choice],
        }
        if usage:
            payload["usage"] = usage
        return f"data: {json.dumps(payload)}\n\n"

    def error(message, kind):
        return f"data: {json.dumps({'error': {'message': message, 'type': kind}})}\n\n"

    yield chunk({"role": "assistant", "content": ""})
    # a reattaching client starts over: replay the current attempt only
    # heartbeat: SSE comments (ignored by clients) keep idle connections (prefill, queue) visibly alive
    async for item in heartbeat(eng.follow(turn, eng.resume_point(turn) if start is None else start), KEEPALIVE):
        if item is TICK:
            yield ": keepalive\n\n"
            continue
        _, event = item
        kind = event["type"]
        if kind == "delta":
            yield chunk(event["delta"], logprobs=event.get("logprobs"))
        elif kind == "finish":
            yield chunk(finish_reason=event["finish_reason"])
        elif kind == "usage" and include_usage:
            yield chunk(usage=event["usage"])
        elif kind == "reset":
            # the client cannot un-see tokens: end with an error, its retry reattaches to the new attempt
            yield error(f"generation restarted ({event.get('reason')}), retry the request", "chatsaver_reset")
            return
        elif kind == "end" and event["state"] != DONE:
            yield error(event.get("error") or event["state"], event["state"])
            return
    yield "data: [DONE]\n\n"


async def _forward(request: Request, path: str, content: bytes | None = None):
    """Stream a request to the LLM server and its response back, untouched."""
    eng = engine(request)
    client = eng.client
    skip = _SKIP_HEADERS
    if eng.settings.api_key or eng.settings.upstream_key:
        # the client's key is chatsaver's (or chatsaver has the LLM's own): never pass it on
        skip = skip | {"authorization", "x-api-key"}
    upstream = client.build_request(
        request.method,
        path,
        params=request.query_params,
        headers={k: v for k, v in request.headers.items() if k.lower() not in skip},
        content=content if content is not None else await request.body(),
    )
    try:
        response = await client.send(upstream, stream=True)
    except httpx.HTTPError as exc:
        return JSONResponse({"error": {"message": f"LLM server unreachable: {exc}", "type": "upstream"}}, 502)

    async def body():
        if response.is_stream_consumed:  # transports that return the body already read
            yield response.content
        else:
            async for piece in response.aiter_raw():
                yield piece

    return StreamingResponse(
        body(),
        status_code=response.status_code,
        headers={k: v for k, v in response.headers.items() if k.lower() not in _SKIP_HEADERS},
        background=BackgroundTask(response.aclose),
    )


@router.get("/upstream/health")
async def upstream_health(request: Request):
    try:
        response = await engine(request).client.get("/health", timeout=5)
        return {"upstream": response.status_code == 200}
    except httpx.HTTPError as exc:
        return {"upstream": False, "error": str(exc)}


@router.api_route("/v1/{path:path}", methods=["GET", "POST", "PUT", "PATCH", "DELETE"])
async def passthrough(request: Request, path: str):
    return await _forward(request, f"/v1/{path}")
