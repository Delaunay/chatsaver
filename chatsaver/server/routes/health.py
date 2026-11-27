"""Health check route."""

from fastapi import APIRouter

from chatsaver import __version__

router = APIRouter()


@router.get("/health")
async def health():
    return {"status": "ok"}


@router.get("/version")
async def version():
    return {"version": __version__}
