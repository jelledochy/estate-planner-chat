from __future__ import annotations

import datetime as dt
import json
import logging
from functools import lru_cache
from pathlib import Path
from typing import Any

from fastapi import APIRouter, HTTPException, Query
from pydantic import ValidationError

from app.models.documents import DocumentDetail, DocumentSummary

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/documents", tags=["documents"])

BACKEND_DIR = Path(__file__).resolve().parents[2]
MANIFEST_PATH = BACKEND_DIR / "data" / "artifacts" / "documents_manifest.json"
DOCUMENTS_TEXT_DIR = BACKEND_DIR / "data" / "documents"


@lru_cache(maxsize=1)
def _load_manifest_items() -> list[dict[str, Any]]:
    if not MANIFEST_PATH.exists():
        return []

    try:
        raw_data = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        logger.exception("Failed to read documents manifest from %s", MANIFEST_PATH)
        return []

    if not isinstance(raw_data, list):
        logger.warning("Unexpected manifest payload type: %s", type(raw_data).__name__)
        return []

    return [item for item in raw_data if isinstance(item, dict)]


def _normalize_optional_string(value: Any) -> str | None:
    normalized = str(value or "").strip()
    return normalized or None


def _normalize_string_list(value: Any) -> list[str]:
    if value is None:
        return []

    if isinstance(value, list):
        values = value
    else:
        values = [value]

    normalized: list[str] = []
    for item in values:
        text = str(item or "").strip()
        if text:
            normalized.append(text)

    return normalized


def _normalize_parties(value: Any) -> dict[str, list[str]]:
    if not isinstance(value, dict):
        return {}

    parties: dict[str, list[str]] = {}
    for raw_role, raw_names in value.items():
        role = str(raw_role or "").strip()
        if not role:
            continue

        if isinstance(raw_names, list):
            names = _normalize_string_list(raw_names)
        else:
            names = _normalize_string_list([raw_names])

        if names:
            parties[role] = names

    return parties


def _normalize_property(value: Any) -> dict[str, Any] | None:
    if value is None:
        return None
    if not isinstance(value, dict):
        return None

    normalized: dict[str, Any] = {}
    for raw_key, raw_value in value.items():
        key = str(raw_key or "").strip()
        if not key:
            continue
        normalized[key] = raw_value

    return normalized or None


def _normalize_date(value: Any) -> dt.date | None:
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


def _normalize_amount(value: Any) -> float | None:
    if value is None:
        return None

    try:
        amount = float(value)
    except (TypeError, ValueError):
        return None

    if amount < 0:
        return None

    return amount


def _to_document_summary(item: dict[str, Any]) -> DocumentSummary | None:
    document_id = _normalize_optional_string(item.get("document_id"))
    filename = _normalize_optional_string(item.get("filename"))

    if not document_id or not filename:
        return None

    payload = {
        "document_id": document_id,
        "filename": filename,
        "document_type": _normalize_optional_string(item.get("type")) or "unknown",
        "date": _normalize_date(item.get("date")),
        "parties": _normalize_parties(item.get("parties")),
        "property": _normalize_property(item.get("property")),
        "amount": _normalize_amount(item.get("amount")),
        "references": _normalize_string_list(item.get("references")),
        "notes": _normalize_optional_string(item.get("notes")),
    }

    try:
        return DocumentSummary.model_validate(payload)
    except ValidationError:
        logger.warning("Skipping invalid manifest item for document_id=%s", document_id)
        return None


def _get_document_summaries() -> list[DocumentSummary]:
    summaries: list[DocumentSummary] = []
    for item in _load_manifest_items():
        summary = _to_document_summary(item)
        if summary is None:
            continue
        summaries.append(summary)

    summaries.sort(
        key=lambda summary: (
            summary.date or dt.date.min,
            summary.document_id,
        ),
        reverse=True,
    )
    return summaries


def _matches_party_filter(summary: DocumentSummary, party_query: str) -> bool:
    wanted = party_query.casefold()
    for names in summary.parties.values():
        if any(wanted in name.casefold() for name in names):
            return True
    return False


def _matches_search_filter(summary: DocumentSummary, search_query: str) -> bool:
    haystacks: list[str] = [
        summary.document_id,
        summary.filename,
        str(summary.document_type),
        summary.notes or "",
        " ".join(summary.references),
    ]

    for names in summary.parties.values():
        haystacks.extend(names)

    if summary.property_details:
        haystacks.extend(str(value) for value in summary.property_details.values())

    text = " ".join(haystacks).casefold()
    return search_query.casefold() in text


def _load_document_text(document_id: str) -> str:
    text_path = (DOCUMENTS_TEXT_DIR / f"{document_id}.txt").resolve()

    try:
        text_path.relative_to(DOCUMENTS_TEXT_DIR.resolve())
    except ValueError:
        return ""

    if not text_path.exists():
        return ""

    try:
        return text_path.read_text(encoding="utf-8")
    except OSError:
        logger.exception("Failed reading extracted text file %s", text_path)
        return ""


@router.get("", response_model=list[DocumentSummary])
def list_documents(
    document_type: str | None = Query(default=None, description="Filter by document type."),
    party: str | None = Query(default=None, description="Filter by party name."),
    search: str | None = Query(
        default=None,
        description="Case-insensitive search across id, filename, notes, references, and parties.",
    ),
) -> list[DocumentSummary]:
    summaries = _get_document_summaries()

    normalized_document_type = _normalize_optional_string(document_type)
    if normalized_document_type:
        wanted_type = normalized_document_type.casefold()
        summaries = [
            summary
            for summary in summaries
            if str(summary.document_type).casefold() == wanted_type
        ]

    normalized_party = _normalize_optional_string(party)
    if normalized_party:
        summaries = [
            summary
            for summary in summaries
            if _matches_party_filter(summary, normalized_party)
        ]

    normalized_search = _normalize_optional_string(search)
    if normalized_search:
        summaries = [
            summary
            for summary in summaries
            if _matches_search_filter(summary, normalized_search)
        ]

    return summaries


@router.get("/{document_id}", response_model=DocumentDetail)
def get_document(document_id: str) -> DocumentDetail:
    normalized_document_id = _normalize_optional_string(document_id)
    if not normalized_document_id:
        raise HTTPException(status_code=404, detail="Document not found.")

    summary = next(
        (
            item
            for item in _get_document_summaries()
            if item.document_id == normalized_document_id
        ),
        None,
    )
    if summary is None:
        detail = f"Document '{normalized_document_id}' not found."
        raise HTTPException(status_code=404, detail=detail)

    detail_payload = summary.model_dump(by_alias=True)
    detail_payload["full_text"] = _load_document_text(summary.document_id)
    return DocumentDetail.model_validate(detail_payload)
