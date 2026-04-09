"""SQLAlchemy models for storing RAG interactions and metrics."""

from __future__ import annotations

from datetime import datetime
from typing import Optional

from sqlalchemy import JSON, Column, DateTime, Float, ForeignKey, Index, Integer, String, Text
from sqlalchemy.ext.declarative import declarative_base
from sqlalchemy.orm import relationship

Base = declarative_base()


class RAGInteraction(Base):
    """Store each user question and RAG pipeline response."""

    __tablename__ = "rag_interactions"

    id = Column(Integer, primary_key=True, index=True)

    # Question and Answer
    user_question = Column(Text, nullable=False, index=True)
    llm_answer = Column(Text, nullable=False)

    # Configuration used
    retrieval_method = Column(String(50), nullable=False, index=True)  # semantic, keyword, hybrid
    llm_model = Column(String(100), nullable=False, index=True)  # gpt-4o, gpt-4o-mini, etc
    top_k = Column(Integer, nullable=False, default=5)

    # Timestamps
    created_at = Column(DateTime, nullable=False, default=datetime.utcnow, index=True)
    query_duration_ms = Column(Float, nullable=True)  # milliseconds

    # Token tracking
    prompt_tokens = Column(Integer, nullable=True)
    completion_tokens = Column(Integer, nullable=True)
    total_tokens = Column(Integer, nullable=True)

    # Cost estimation (USD)
    estimated_cost = Column(Float, nullable=True)

    # Relationship
    retrieved_documents = relationship(
        "RetrievedDocument", back_populates="interaction", cascade="all, delete-orphan"
    )
    evaluation = relationship("InteractionEvaluation", back_populates="interaction", uselist=False)

    __table_args__ = (
        Index("ix_rag_interactions_created_at_retrieval", "created_at", "retrieval_method"),
        Index("ix_rag_interactions_created_at_model", "created_at", "llm_model"),
    )


class RetrievedDocument(Base):
    """Store documents retrieved for each RAG interaction."""

    __tablename__ = "retrieved_documents"

    id = Column(Integer, primary_key=True, index=True)

    # Foreign key
    interaction_id = Column(Integer, ForeignKey("rag_interactions.id"), nullable=False, index=True)

    # Document info
    document_id = Column(String(255), nullable=False, index=True)
    chunk_id = Column(String(255), nullable=False, index=True)
    document_type = Column(String(100), nullable=True)
    filename = Column(String(255), nullable=True)

    # Ranking
    rank = Column(Integer, nullable=False)  # 1st, 2nd, 3rd result, etc
    page_numbers = Column(JSON, nullable=True)  # [1, 2, 3]
    excerpt = Column(Text, nullable=True)  # Preview of content

    # Scoring (filled by later evaluation)
    relevance_score = Column(Float, nullable=True)  # 0-100
    is_answer_source = Column(
        Integer, nullable=True, default=0
    )  # 1 if contains answer, 0 otherwise

    created_at = Column(DateTime, nullable=False, default=datetime.utcnow)

    # Relationship
    interaction = relationship("RAGInteraction", back_populates="retrieved_documents")

    __table_args__ = (Index("ix_retrieved_documents_interaction_rank", "interaction_id", "rank"),)


class InteractionEvaluation(Base):
    """Store LLM-as-judge evaluation results."""

    __tablename__ = "interaction_evaluations"

    id = Column(Integer, primary_key=True, index=True)

    # Foreign key
    interaction_id = Column(
        Integer, ForeignKey("rag_interactions.id"), nullable=False, index=True, unique=True
    )

    # Judge info
    judge_model = Column(String(100), nullable=False)  # which model judged

    # Scores
    relevance_score = Column(Float, nullable=False)  # 0-100, how relevant were retrieved docs
    answer_found = Column(Integer, nullable=False)  # 1 if answer found, 0 otherwise
    reasoning = Column(Text, nullable=True)  # why the judge gave this score

    # Judge tokens
    judge_prompt_tokens = Column(Integer, nullable=True)
    judge_completion_tokens = Column(Integer, nullable=True)

    created_at = Column(DateTime, nullable=False, default=datetime.utcnow, index=True)

    # Relationship
    interaction = relationship("RAGInteraction", back_populates="evaluation")
