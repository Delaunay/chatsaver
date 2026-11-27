"""API routes."""

from fastapi import APIRouter

from .health import router as health_router
from .llm import router as llm_router
from .openai import router as openai_router
from .sessions import router as sessions_router

router = APIRouter()
router.include_router(health_router, tags=["health"])
router.include_router(sessions_router, tags=["sessions"])
router.include_router(openai_router, tags=["openai"])
router.include_router(llm_router, tags=["llm"])
