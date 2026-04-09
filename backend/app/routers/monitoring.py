"""Monitoring API endpoints for Grafana dashboards."""

from __future__ import annotations

import logging
from datetime import datetime, timedelta

from fastapi import APIRouter, Query

from app.monitoring.database import get_db_service

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/monitoring", tags=["monitoring"])


@router.get("/health")
def get_health():
    """Check if monitoring database is healthy."""
    try:
        db = get_db_service()
        db.get_metrics()
        return {"status": "healthy", "timestamp": datetime.utcnow().isoformat()}
    except Exception as e:
        return {"status": "unhealthy", "error": str(e)}


@router.get("/metrics")
def get_metrics(
    retrieval_method: str | None = Query(None),
    llm_model: str | None = Query(None),
):
    """
    Get aggregated metrics for dashboard.

    Query Parameters:
    - retrieval_method: Filter by "semantic", "keyword", or "hybrid"
    - llm_model: Filter by model name
    """
    db = get_db_service()
    metrics = db.get_metrics(
        retrieval_method=retrieval_method,
        llm_model=llm_model,
    )
    return metrics


@router.get("/interactions")
def get_recent_interactions(
    limit: int = Query(100, ge=1, le=1000),
    retrieval_method: str | None = Query(None),
):
    """
    Get recent interactions for time series visualization.

    Example response:
    [
      {
        "interaction_id": 123,
        "timestamp": "2024-01-15T10:30:42.123456",
        "retrieval_method": "hybrid",
        "llm_model": "gpt-4o-mini",
        "total_tokens": 450,
        "estimated_cost": 0.0025,
        "query_duration_ms": 1250.5,
        "relevance_score": 82.5,
        "answer_found": true
      }
    ]
    """
    db = get_db_service()
    return db.get_interactions_by_time(limit=limit, retrieval_method=retrieval_method)


@router.get("/top-questions")
def get_top_questions(limit: int = Query(10, ge=1, le=100)):
    """
    Get most frequently asked questions.

    Example response:
    [
      {
        "question": "Who are the parties involved?",
        "count": 15
      }
    ]
    """
    db = get_db_service()
    return db.get_top_questions(limit=limit)


@router.get("/document-usage")
def get_document_usage(limit: int = Query(20, ge=1, le=100)):
    """
    Get most frequently retrieved documents and their average relevance.

    Example response:
    [
      {
        "document_id": "purchase_001",
        "filename": "purchase_001.txt",
        "retrieval_count": 42,
        "avg_relevance": 78.5
      }
    ]
    """
    db = get_db_service()
    return db.get_document_usage(limit=limit)


@router.get("/performance")
def get_performance_stats():
    """
    Get performance statistics.

    Returns metrics about query latency and token usage.
    """
    db = get_db_service()
    interactions = db.get_interactions_by_time(limit=1000)

    if not interactions:
        return {
            "avg_query_duration_ms": 0,
            "max_query_duration_ms": 0,
            "min_query_duration_ms": 0,
            "avg_tokens_per_query": 0,
            "total_queries": 0,
        }

    durations = [i["query_duration_ms"] for i in interactions if i["query_duration_ms"]]
    tokens = [i["total_tokens"] for i in interactions if i["total_tokens"]]

    return {
        "avg_query_duration_ms": sum(durations) / len(durations) if durations else 0,
        "max_query_duration_ms": max(durations) if durations else 0,
        "min_query_duration_ms": min(durations) if durations else 0,
        "avg_tokens_per_query": sum(tokens) / len(tokens) if tokens else 0,
        "total_queries": len(interactions),
    }


@router.get("/cost-analysis")
def get_cost_analysis():
    """
    Get cost analysis by model and retrieval method.
    """
    db = get_db_service()
    interactions = db.get_interactions_by_time(limit=10000)

    if not interactions:
        return {"total_cost": 0, "by_model": {}, "by_method": {}}

    total_cost = 0
    by_model = {}
    by_method = {}

    for interaction in interactions:
        cost = interaction.get("estimated_cost") or 0
        total_cost += cost

        # By model
        model = interaction.get("llm_model", "unknown")
        if model not in by_model:
            by_model[model] = {"cost": 0, "count": 0}
        by_model[model]["cost"] += cost
        by_model[model]["count"] += 1

        # By retrieval method
        method = interaction.get("retrieval_method", "unknown")
        if method not in by_method:
            by_method[method] = {"cost": 0, "count": 0}
        by_method[method]["cost"] += cost
        by_method[method]["count"] += 1

    return {
        "total_cost": round(total_cost, 4),
        "by_model": {
            model: {
                "total_cost": round(stats["cost"], 4),
                "avg_cost": round(stats["cost"] / stats["count"], 6) if stats["count"] else 0,
                "queries": stats["count"],
            }
            for model, stats in by_model.items()
        },
        "by_method": {
            method: {
                "total_cost": round(stats["cost"], 4),
                "avg_cost": round(stats["cost"] / stats["count"], 6) if stats["count"] else 0,
                "queries": stats["count"],
            }
            for method, stats in by_method.items()
        },
    }


@router.get("/retrieval-comparison")
def get_retrieval_comparison():
    """
    Compare metrics across different retrieval methods.
    """
    db = get_db_service()

    methods = ["semantic", "keyword", "hybrid"]
    comparison = {}

    for method in methods:
        metrics = db.get_metrics(retrieval_method=method)
        comparison[method] = metrics

    return comparison
