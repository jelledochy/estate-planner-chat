from __future__ import annotations

import logging
from collections.abc import Callable
from typing import Any

from fastapi import APIRouter, HTTPException, Query
from neo4j.exceptions import AuthError, Neo4jError, ServiceUnavailable

from app.models.graph import GraphResponse, QuerySubgraphRequest
from app.services.graph_service import (
    DEFAULT_MAX_NODES,
    DEFAULT_MAX_SEED_PEOPLE,
    DEFAULT_MAX_SEED_PROPERTIES,
    DEFAULT_SUBGRAPH_DEPTH,
    MAX_ALLOWED_DEPTH,
    MAX_ALLOWED_NODES,
    GraphService,
)

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/graph", tags=["graph"])


def _run_graph_operation(operation: Callable[[GraphService], dict[str, Any]]) -> GraphResponse:
    try:
        with GraphService() as graph_service:
            payload = operation(graph_service)
    except (ServiceUnavailable, AuthError) as exc:
        logger.exception("Neo4j is unavailable while handling graph request")
        raise HTTPException(
            status_code=503,
            detail=(
                "Knowledge graph service is unavailable. "
                "Ensure Neo4j is running and credentials are valid."
            ),
        ) from exc
    except Neo4jError as exc:
        logger.exception("Neo4j query failed while handling graph request")
        raise HTTPException(status_code=500, detail="Knowledge graph query failed.") from exc

    return GraphResponse.model_validate(payload)


@router.get("", response_model=GraphResponse)
def get_full_graph(
    max_nodes: int = Query(default=DEFAULT_MAX_NODES, ge=1, le=MAX_ALLOWED_NODES),
) -> GraphResponse:
    return _run_graph_operation(
        lambda graph_service: graph_service.get_full_graph(max_nodes=max_nodes)
    )


@router.post("/subgraph", response_model=GraphResponse)
def get_query_subgraph(request: QuerySubgraphRequest) -> GraphResponse:
    return _run_graph_operation(
        lambda graph_service: graph_service.get_query_subgraph(
            request.query,
            depth=request.depth,
            max_nodes=request.max_nodes,
            max_seed_people=request.max_seed_people,
            max_seed_properties=request.max_seed_properties,
        )
    )


@router.get("/subgraph", response_model=GraphResponse)
def get_query_subgraph_from_params(
    query: str = Query(default="", description="User query used to derive the subgraph seeds."),
    depth: int = Query(default=DEFAULT_SUBGRAPH_DEPTH, ge=1, le=MAX_ALLOWED_DEPTH),
    max_nodes: int = Query(default=DEFAULT_MAX_NODES, ge=1, le=MAX_ALLOWED_NODES),
    max_seed_people: int = Query(default=DEFAULT_MAX_SEED_PEOPLE, ge=1, le=MAX_ALLOWED_NODES),
    max_seed_properties: int = Query(
        default=DEFAULT_MAX_SEED_PROPERTIES,
        ge=1,
        le=MAX_ALLOWED_NODES,
    ),
) -> GraphResponse:
    request = QuerySubgraphRequest(
        query=query,
        depth=depth,
        max_nodes=max_nodes,
        max_seed_people=max_seed_people,
        max_seed_properties=max_seed_properties,
    )
    return get_query_subgraph(request)
