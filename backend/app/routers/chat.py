from __future__ import annotations

import datetime as dt
import json
import logging
from functools import lru_cache
from pathlib import Path
from typing import Any

from fastapi import APIRouter, Depends, HTTPException
from neo4j.exceptions import AuthError, Neo4jError, ServiceUnavailable

from app.models.chat import ChatFilters, ChatRequest, ChatResponse, SourceDocument
from app.models.documents import DocumentChunk
from app.services.graph_grounding_service import GraphGroundingService
from app.services.graph_service import GraphService
from app.services.llm_service import UNCERTAINTY_MESSAGE, LLMService
from app.services.rag_service import RAGService

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/chat", tags=["chat"])

BACKEND_DIR = Path(__file__).resolve().parents[2]
MANIFEST_PATH = BACKEND_DIR / "data" / "artifacts" / "documents_manifest.json"
MAX_EXPANDED_TOP_K = 80
CHAT_EMBEDDING_SEED_COUNT = 6
CHAT_EMBEDDING_EXPANSION_DEPTH = 2
CHAT_EMBEDDING_SUBGRAPH_MAX_NODES = 80


def get_rag_service() -> RAGService:
    return RAGService()


def get_llm_service() -> LLMService:
    return LLMService()


@lru_cache(maxsize=1)
def get_graph_grounding_service() -> GraphGroundingService:
    return GraphGroundingService()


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


def _build_graph_grounding(
    *,
    question: str,
    graph_grounding_service: GraphGroundingService,
) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
    try:
        seed_nodes = graph_grounding_service.retrieve_seed_nodes(
            query=question,
            top_k=CHAT_EMBEDDING_SEED_COUNT,
        )
    except Exception as exc:  # noqa: BLE001
        logger.warning("Chroma seed retrieval failed for chat grounding: %s", exc)
        return None, None

    if not seed_nodes:
        logger.warning("Chroma seed retrieval returned no nodes for query grounding.")
        return None, None

    seed_node_ids = [str(item.get("id") or "").strip() for item in seed_nodes if item.get("id")]
    seed_node_ids = [node_id for node_id in seed_node_ids if node_id]
    if not seed_node_ids:
        return None, None

    try:
        with GraphService() as graph_service:
            subgraph_payload = graph_service.get_seed_subgraph(
                seed_node_ids,
                depth=CHAT_EMBEDDING_EXPANSION_DEPTH,
                max_nodes=CHAT_EMBEDDING_SUBGRAPH_MAX_NODES,
            )
    except (ServiceUnavailable, AuthError) as exc:
        logger.warning("Neo4j unavailable during chat grounding: %s", exc)
        return None, None
    except Neo4jError as exc:
        logger.warning("Neo4j query failed during chat grounding: %s", exc)
        return None, None
    except Exception as exc:  # noqa: BLE001
        logger.warning("Unexpected chat grounding failure: %s", exc)
        return None, None

    subgraph_payload["meta"] = graph_grounding_service.build_subgraph_meta(
        seed_nodes=seed_nodes,
        retrieval_depth=CHAT_EMBEDDING_EXPANSION_DEPTH,
    )

    grounding_payload = graph_grounding_service.build_grounding_from_seed_nodes(
        seed_nodes=seed_nodes,
        subgraph_payload=subgraph_payload,
    )

    return grounding_payload, subgraph_payload


@router.post("", response_model=ChatResponse)
def post_chat(
    request: ChatRequest,
    rag_service: RAGService = Depends(get_rag_service),  # noqa: B008
    llm_service: LLMService = Depends(get_llm_service),  # noqa: B008
    graph_grounding_service: GraphGroundingService = Depends(get_graph_grounding_service),  # noqa: B008
) -> ChatResponse:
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
            grounding=None,
            grounding_subgraph=None,
            is_uncertain=True,
            uncertainty_message=UNCERTAINTY_MESSAGE,
        )

    sources = _build_sources(selected_chunks, manifest=manifest)
    grounding_payload, subgraph_payload = _build_graph_grounding(
        question=request.question,
        graph_grounding_service=graph_grounding_service,
    )

    answer_text, is_uncertain = llm_service.generate_answer(
        question=request.question,
        chunks=selected_chunks,
        grounding=grounding_payload,
    )
    return llm_service.build_response(
        answer_text=answer_text,
        sources=sources,
        grounding=grounding_payload,
        grounding_subgraph=subgraph_payload,
        is_uncertain=is_uncertain,
    )
