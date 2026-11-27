"""Status / control of the LLM server launched by chatsaver."""

from fastapi import APIRouter, HTTPException, Request

router = APIRouter()


def llm_server(request: Request):
    server = getattr(request.app.state, "llm", None)
    if server is None:
        raise HTTPException(404, "chatsaver did not launch the LLM server (external upstream)")
    return server


@router.get("/llm")
async def llm_status(request: Request):
    return llm_server(request).status()


@router.post("/llm/restart")
async def llm_restart(request: Request):
    server = llm_server(request)
    await server.restart_now()
    return server.status()
