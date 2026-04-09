from __future__ import annotations

import logging

from fastapi import FastAPI

from app.monitoring.database import get_db_service
from app.routers.chat import router as chat_router
from app.routers.documents import router as documents_router
from app.routers.graph import router as graph_router
from app.routers.monitoring import router as monitoring_router

logger = logging.getLogger(__name__)

app = FastAPI(
    title="Estate Planner Chat API",
    version="0.1.0",
    description="Backend API for document chat and knowledge-graph exploration.",
)


@app.on_event("startup")
def startup_event():
    """Initialize database on startup."""
    try:
        db = get_db_service()
        logger.info("RAG monitoring database initialized")
    except Exception as e:
        logger.warning(f"Failed to initialize monitoring database: {e}")


@app.get("/health", tags=["health"])
def health() -> dict[str, str]:
    return {"status": "ok"}


app.include_router(chat_router)
app.include_router(documents_router)
app.include_router(graph_router)
app.include_router(monitoring_router)
