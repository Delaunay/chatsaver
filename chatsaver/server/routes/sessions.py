"""Native session API: create sessions, submit turns, follow / resume their streams."""

from __future__ import annotations

import json

from fastapi import APIRouter, Header, HTTPException, Request
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from chatsaver.engine import Busy, Engine
from chatsaver.store import NotFound, StoreError

router = APIRouter()


class SessionCreate(BaseModel):
    session_id: str | None = None  # pick your own id (idempotent: returns the existing session)
    model: str | None = None
    params: dict = Field(default_factory=dict)  # default sampling params for every turn
    system: str | None = None
    title: str | None = None


class TurnCreate(BaseModel):
    messages: list[dict]  # new messages, appended to the session history
    params: dict = Field(default_factory=dict)
    request_id: str | None = None  # idempotency key: resubmitting it reattaches to the same turn
    stream: bool = False  # stream the events (SSE) instead of returning immediately
    wait: bool = False  # block until the turn is finished (ignored when stream=true)


class Retry(BaseModel):
    continue_partial: bool = False  # keep the partial answer and ask the LLM to continue it


def engine(request: Request) -> Engine:
    return request.app.state.engine


def get_session(request: Request, session_id: str):
    try:
        return engine(request).store.get(session_id)
    except NotFound as exc:
        raise HTTPException(404, str(exc)) from exc
    except StoreError as exc:
        raise HTTPException(400, str(exc)) from exc


def get_turn(request: Request, session_id: str, turn: int):
    try:
        return get_session(request, session_id).turn(turn)
    except NotFound as exc:
        raise HTTPException(404, str(exc)) from exc


def sse(events):
    async def gen():
        async for index, event in events:
            prefix = f"id: {index}\n" if index is not None else "event: end\n"
            yield f"{prefix}data: {json.dumps(event)}\n\n"

    return StreamingResponse(gen(), media_type="text/event-stream", headers={"Cache-Control": "no-cache"})


def resume_offset(offset: int | None, last_event_id: str | None) -> int:
    if offset is not None:
        return offset
    if last_event_id is not None and last_event_id.isdigit():
        return int(last_event_id) + 1
    return 0


@router.post("/sessions")
async def create_session(request: Request, body: SessionCreate):
    store = engine(request).store
    try:
        if body.session_id:
            session = store.get_or_create(
                body.session_id, model=body.model, params=body.params, system=body.system, title=body.title
            )
        else:
            session = store.create(model=body.model, params=body.params, system=body.system, title=body.title)
    except StoreError as exc:
        raise HTTPException(400, str(exc)) from exc
    return session.summary()


@router.get("/sessions")
async def list_sessions(request: Request):
    return [s.summary() for s in engine(request).store.list()]


@router.get("/sessions/{session_id}")
async def show_session(request: Request, session_id: str):
    session = get_session(request, session_id)
    return {**session.summary(), "turn_list": [t.summary() for t in session.turns()]}


@router.get("/sessions/{session_id}/messages")
async def session_messages(request: Request, session_id: str):
    return get_session(request, session_id).history()


@router.post("/sessions/{session_id}/turns")
async def create_turn(request: Request, session_id: str, body: TurnCreate):
    eng = engine(request)
    session = get_session(request, session_id)
    try:
        turn = eng.submit(session, body.messages, body.params, body.request_id)
    except Busy as exc:
        raise HTTPException(409, str(exc)) from exc
    if body.stream:
        return sse(eng.follow(turn, 0))
    if body.wait:
        await eng.wait(turn)
    return turn.summary()


@router.get("/sessions/{session_id}/turns/{turn}")
async def show_turn(request: Request, session_id: str, turn: int):
    return get_turn(request, session_id, turn).summary()


@router.get("/sessions/{session_id}/turns/{turn}/events")
async def turn_events(
    request: Request,
    session_id: str,
    turn: int,
    offset: int | None = None,
    last_event_id: str | None = Header(default=None),
):
    """Replay the turn's events from ``offset`` (or ``Last-Event-ID`` + 1) and tail it."""
    t = get_turn(request, session_id, turn)
    return sse(engine(request).follow(t, resume_offset(offset, last_event_id)))


@router.post("/sessions/{session_id}/turns/{turn}/retry")
async def retry_turn(request: Request, session_id: str, turn: int, body: Retry | None = None):
    t = get_turn(request, session_id, turn)
    try:
        engine(request).retry(t, continue_partial=bool(body and body.continue_partial))
    except Busy as exc:
        raise HTTPException(409, str(exc)) from exc
    return t.summary()


@router.post("/sessions/{session_id}/turns/{turn}/cancel")
async def cancel_turn(request: Request, session_id: str, turn: int):
    t = get_turn(request, session_id, turn)
    cancelled = await engine(request).cancel(t)
    return {**t.summary(), "cancelled": cancelled}
