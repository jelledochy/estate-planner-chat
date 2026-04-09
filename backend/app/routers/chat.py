from __future__ import annotations

import datetime as dt
import json
import logging
import time
from functools import lru_cache
from pathlib import Path
from typing import Any, Optional

from fastapi import APIRouter, Depends, HTTPException

from app.models.chat import ChatFilters, ChatRequest, ChatResponse, SourceDocument
from app.models.documents import DocumentChunk
from app.monitoring.database import get_db_service
from app.services.llm_service import UNCERTAINTY_MESSAGE, LLMService
from app.services.rag_service import RAGService

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/chat", tags=["chat"])

BACKEND_DIR = Path(__file__).resolve().parents[2]
MANIFEST_PATH = BACKEND_DIR / "data" / "artifacts" / "documents_manifest.json"
MAX_EXPANDED_TOP_K = 80


def get_rag_service() -> RAGService:
    return RAGService()


def get_llm_service() -> LLMService:
    return LLMService()


def _log_interaction_async(
    user_question: str,
    llm_answer: str,
    retrieval_method: str,
    llm_model: str,
    retrieved_chunks: list[DocumentChunk],
    top_k: int,
    query_duration_ms: float,
) -> None:
    """
    Log RAG interaction to database.

    This runs synchronously but errors won't break the response.
    For true async, consider moving to a background task queue.
    """
    try:
        db = get_db_service()

        # Convert chunks to dict format for logging
        chunk_dicts = [
            {
                "chunk_id": chunk.chunk_id,
                "text": chunk.text,
                "metadata": {
                    "document_id": chunk.metadata.document_id,
                    "document_type": chunk.metadata.document_type,
                    "page_numbers": chunk.metadata.page_numbers,
                    "filename": None,
                },
            }
            for chunk in retrieved_chunks
        ]

        db.log_rag_interaction(
            user_question=user_question,
            llm_answer=llm_answer,
            retrieval_method=retrieval_method,
            llm_model=llm_model,
            retrieved_chunks=chunk_dicts,
            top_k=top_k,
            query_duration_ms=query_duration_ms,
        )
    except Exception as e:
        logger.warning(f"Failed to log interaction to database: {e}")


@lru_cache(maxsize=1)
def get_documents_manifest() -> dict[str, dict[str, Any]]:
    if not MANIFEST_PATH.exists():
        return {}

    try:
        raw_data = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        logger.exception("Failed to read documents manifest from %s", MANIFEST_PATH)
        return {}

    if not isinstance(raw_data, list):
        return {}

    manifest: dict[str, dict[str, Any]] = {}
    for item in raw_data:
        if not isinstance(item, dict):
            continue

        document_id = str(item.get("document_id") or "").strip()
        if not document_id:
            continue
        manifest[document_id] = item

    return manifest


def _normalize_excerpt(text: str, *, max_length: int = 240) -> str:
    normalized = " ".join(text.split())
    if len(normalized) <= max_length:
        return normalized
    return normalized[: max_length - 3].rstrip() + "..."


def _coerce_date(value: Any) -> dt.date | None:
    if isinstance(value, dt.datetime):
        return value.date()
    if isinstance(value, dt.date):
        return value
    if isinstance(value, str):
        try:
            return dt.date.fromisoformat(value.strip())
        except ValueError:
            return None
    return None


def _is_date_in_range(
    document_date: dt.date | None,
    *,
    date_from: dt.date | None,
    date_to: dt.date | None,
) -> bool:
    if document_date is None:
        return False
    if date_from and document_date < date_from:
        return False
    if date_to and document_date > date_to:
        return False
    return True


def _apply_date_filters(
    chunks: list[DocumentChunk],
    *,
    filters: ChatFilters | None,
    manifest: dict[str, dict[str, Any]],
) -> list[DocumentChunk]:
    if filters is None or (filters.date_from is None and filters.date_to is None):
        return chunks

    filtered_chunks: list[DocumentChunk] = []
    for chunk in chunks:
        raw_manifest_entry = manifest.get(chunk.metadata.document_id) or {}
        document_date = _coerce_date(raw_manifest_entry.get("date"))
        if _is_date_in_range(
            document_date,
            date_from=filters.date_from,
            date_to=filters.date_to,
        ):
            filtered_chunks.append(chunk)
    return filtered_chunks


def _build_sources(
    chunks: list[DocumentChunk],
    *,
    manifest: dict[str, dict[str, Any]],
) -> list[SourceDocument]:
    grouped: dict[str, SourceDocument] = {}
    for chunk in chunks:
        document_id = chunk.metadata.document_id
        manifest_entry = manifest.get(document_id) or {}

        source = grouped.get(document_id)
        if source is None:
            filename = manifest_entry.get("filename")
            document_type = manifest_entry.get("type") or chunk.metadata.document_type or "unknown"

            source = SourceDocument(
                document_id=document_id,
                filename=str(filename) if filename else None,
                document_type=str(document_type),
            )
            grouped[document_id] = source

        for raw_page in chunk.metadata.page_numbers:
            try:
                page_number = int(raw_page)
            except (TypeError, ValueError):
                continue
            if page_number > 0 and page_number not in source.page_numbers:
                source.page_numbers.append(page_number)

        if source.excerpt is None:
            source.excerpt = _normalize_excerpt(chunk.text, max_length=220)

    for source in grouped.values():
        source.page_numbers.sort()

    return list(grouped.values())


@router.post("", response_model=ChatResponse)
def post_chat(
    request: ChatRequest,
    rag_service: RAGService = Depends(get_rag_service),  # noqa: B008
    llm_service: LLMService = Depends(get_llm_service),  # noqa: B008
) -> ChatResponse:
    start_time = time.time()
    manifest = get_documents_manifest()

    retrieval_top_k = request.top_k
    if request.filters and (request.filters.date_from or request.filters.date_to):
        retrieval_top_k = min(max(request.top_k * 4, request.top_k), MAX_EXPANDED_TOP_K)

    try:
        retrieved_chunks = rag_service.search(
            request.question,
            top_k=retrieval_top_k,
            filters=request.filters,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:  # noqa: BLE001
        logger.exception("RAG retrieval failed for chat request")
        raise HTTPException(
            status_code=503,
            detail=(
                "Chat retrieval service is unavailable. "
                "Ensure embeddings are generated and dependencies are available."
            ),
        ) from exc

    filtered_chunks = _apply_date_filters(
        retrieved_chunks,
        filters=request.filters,
        manifest=manifest,
    )
    selected_chunks = filtered_chunks[: request.top_k]

    if not selected_chunks:
        return ChatResponse(
            answer="I couldn't find enough supporting text in the indexed documents.",
            sources=[],
            structured_answer=None,
            is_uncertain=True,
            uncertainty_message=UNCERTAINTY_MESSAGE,
        )

    sources = _build_sources(selected_chunks, manifest=manifest)
    answer_text, is_uncertain = llm_service.generate_answer(
        question=request.question,
        chunks=selected_chunks,
    )

    response = llm_service.build_response(
        answer_text=answer_text,
        sources=sources,
        is_uncertain=is_uncertain,
    )

    # Log interaction to database (non-blocking)
    try:
        _log_interaction_async(
            user_question=request.question,
            llm_answer=answer_text,
            retrieval_method="hybrid",  # or could be from request
            llm_model=llm_service.model_name,
            retrieved_chunks=selected_chunks,
            top_k=request.top_k,
            query_duration_ms=(time.time() - start_time) * 1000,
        )
    except Exception as e:
        logger.warning(f"Failed to log interaction: {e}")

    return response
