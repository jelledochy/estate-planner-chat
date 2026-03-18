from __future__ import annotations

from datetime import date

from pydantic import Field

from app.models import AppBaseModel
from app.models.documents import DocumentType
from app.models.entities import TransactionType


class ChatFilters(AppBaseModel):
    document_types: list[DocumentType | str] = Field(default_factory=list)
    person_names: list[str] = Field(default_factory=list)
    document_ids: list[str] = Field(default_factory=list)
    date_from: date | None = None
    date_to: date | None = None


class ChatRequest(AppBaseModel):
    question: str = Field(..., min_length=1)
    filters: ChatFilters | None = None
    top_k: int = Field(default=5, ge=1, le=20)


class SourceDocument(AppBaseModel):
    document_id: str = Field(..., min_length=1)
    filename: str | None = None
    document_type: DocumentType | str | None = None
    page_numbers: list[int] = Field(default_factory=list)
    excerpt: str | None = None


class StructuredTransaction(AppBaseModel):
    transaction_type: TransactionType | None = None
    from_parties: list[str] = Field(default_factory=list)
    to_parties: list[str] = Field(default_factory=list)
    property_address: str | None = None
    amount: int | None = Field(default=None, ge=0)
    date: date | None = None
    source_document_id: str | None = None


class StructuredAnswer(AppBaseModel):
    summary: str | None = None
    transactions: list[StructuredTransaction] = Field(default_factory=list)
    people: list[str] = Field(default_factory=list)
    properties: list[str] = Field(default_factory=list)
    uncertainties: list[str] = Field(default_factory=list)


class ChatResponse(AppBaseModel):
    answer: str = Field(..., min_length=1)
    sources: list[SourceDocument] = Field(default_factory=list)
    confidence: float = Field(default=0.0, ge=0.0, le=1.0)
    structured_answer: StructuredAnswer | None = None
