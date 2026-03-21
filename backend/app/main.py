from __future__ import annotations

from fastapi import FastAPI

from app.routers.chat import router as chat_router
from app.routers.documents import router as documents_router
from app.routers.graph import router as graph_router

app = FastAPI(
    title="Estate Planner Chat API",
    version="0.1.0",
    description="Backend API for document chat and knowledge-graph exploration.",
)


@app.get("/health", tags=["health"])
def health() -> dict[str, str]:
    return {"status": "ok"}


app.include_router(chat_router)
app.include_router(documents_router)
app.include_router(graph_router)
