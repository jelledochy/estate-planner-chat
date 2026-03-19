from __future__ import annotations

import os
from typing import Any

import httpx
import streamlit as st
from streamlit_agraph import Config, Edge, Node, agraph

DEFAULT_API_BASE_URL = os.getenv("BACKEND_API_URL", "http://localhost:8000")
DEFAULT_QUERY = "What did Hendrik donate to Sophie?"

st.title("Knowledge Graph")
st.caption("Query the backend and render a graph subnetwork with streamlit-agraph.")


@st.cache_data(show_spinner=False, ttl=120)
def fetch_query_subgraph(api_base_url: str, payload: dict[str, Any]) -> dict[str, Any]:
    url = f"{api_base_url.rstrip('/')}" + "/api/graph/subgraph"
    with httpx.Client(timeout=30.0) as client:
        response = client.post(url, json=payload)
        response.raise_for_status()
        return response.json()


@st.cache_data(show_spinner=False, ttl=120)
def fetch_full_graph(api_base_url: str, max_nodes: int) -> dict[str, Any]:
    url = f"{api_base_url.rstrip('/')}" + "/api/graph"
    with httpx.Client(timeout=30.0) as client:
        response = client.get(url, params={"max_nodes": max_nodes})
        response.raise_for_status()
        return response.json()


def to_agraph_nodes(raw_nodes: list[dict[str, Any]]) -> list[Node]:
    nodes: list[Node] = []
    for raw in raw_nodes:
        node_id = str(raw.get("id") or "").strip()
        if not node_id:
            continue

        try:
            size = int(raw.get("size", 20))
        except (TypeError, ValueError):
            size = 20

        nodes.append(
            Node(
                id=node_id,
                label=str(raw.get("label") or node_id),
                title=str(raw.get("title") or ""),
                size=max(size, 8),
                color=str(raw.get("color") or "#7F8C8D"),
            )
        )
    return nodes


def to_agraph_edges(raw_edges: list[dict[str, Any]]) -> list[Edge]:
    edges: list[Edge] = []
    for raw in raw_edges:
        source = str(raw.get("source") or "").strip()
        target = str(raw.get("target") or "").strip()
        if not source or not target:
            continue

        edges.append(
            Edge(
                source=source,
                target=target,
                label=str(raw.get("label") or raw.get("type") or "RELATED_TO"),
                title=str(raw.get("title") or ""),
            )
        )
    return edges


def run_subgraph_query(
    *,
    api_base_url: str,
    query: str,
    depth: int,
    max_nodes: int,
    max_seed_people: int,
    max_seed_properties: int,
) -> dict[str, Any]:
    payload = {
        "query": query,
        "depth": depth,
        "max_nodes": max_nodes,
        "max_seed_people": max_seed_people,
        "max_seed_properties": max_seed_properties,
    }
    return fetch_query_subgraph(api_base_url, payload)


def show_request_error(exc: Exception) -> None:
    if isinstance(exc, httpx.HTTPStatusError):
        status_code = exc.response.status_code
        detail = ""
        try:
            response_json = exc.response.json()
            detail = str(response_json.get("detail") or "")
        except Exception:
            detail = exc.response.text

        st.error(f"Backend returned HTTP {status_code}. {detail}".strip())
        return

    if isinstance(exc, httpx.RequestError):
        st.error(
            "Could not reach backend API. "
            "Check that FastAPI is running and API URL is correct."
        )
        return

    st.error(f"Unexpected error while loading graph: {exc}")


api_base_url = st.sidebar.text_input(
    "Backend API URL",
    value=st.session_state.get("graph_api_base_url", DEFAULT_API_BASE_URL),
    help="FastAPI base URL used by the graph page.",
)
st.session_state["graph_api_base_url"] = api_base_url

with st.form("graph-query-form"):
    query = st.text_area(
        "User query",
        value=st.session_state.get("graph_query", DEFAULT_QUERY),
        height=90,
        help="Example: What did Hendrik donate to Sophie?",
    )

    col1, col2, col3 = st.columns(3)
    with col1:
        depth = st.slider("Depth", min_value=1, max_value=3, value=2, step=1)
    with col2:
        max_nodes = st.slider("Max nodes", min_value=10, max_value=500, value=80, step=10)
    with col3:
        max_seed_people = st.number_input(
            "Max seed people",
            min_value=1,
            max_value=500,
            value=3,
            step=1,
        )

    max_seed_properties = st.number_input(
        "Max seed properties",
        min_value=1,
        max_value=500,
        value=3,
        step=1,
    )

    submit_query = st.form_submit_button("Run query", type="primary")
    load_full_graph = st.form_submit_button("Load full graph")

if submit_query:
    st.session_state["graph_query"] = query
    with st.spinner("Loading subgraph from backend..."):
        try:
            graph_payload = run_subgraph_query(
                api_base_url=api_base_url,
                query=query,
                depth=depth,
                max_nodes=max_nodes,
                max_seed_people=int(max_seed_people),
                max_seed_properties=int(max_seed_properties),
            )
            st.session_state["graph_payload"] = graph_payload
        except Exception as exc:  # noqa: BLE001
            show_request_error(exc)

if load_full_graph:
    with st.spinner("Loading full graph from backend..."):
        try:
            graph_payload = fetch_full_graph(api_base_url, max_nodes)
            st.session_state["graph_payload"] = graph_payload
        except Exception as exc:  # noqa: BLE001
            show_request_error(exc)

graph_payload = st.session_state.get("graph_payload")

if not graph_payload:
    st.info("Run a query to load and visualize a graph.")
    st.stop()

raw_nodes = graph_payload.get("nodes") or []
raw_edges = graph_payload.get("edges") or []
meta = graph_payload.get("meta")

agraph_nodes = to_agraph_nodes(raw_nodes)
agraph_edges = to_agraph_edges(raw_edges)

st.write(f"Nodes: {len(agraph_nodes)} | Edges: {len(agraph_edges)}")

if not agraph_nodes:
    st.warning("No nodes returned for this query.")
else:
    config = Config(
        width=1000,
        height=650,
        directed=True,
        physics=True,
        hierarchical=False,
    )
    selected_node_id = agraph(nodes=agraph_nodes, edges=agraph_edges, config=config)

    if selected_node_id:
        node_by_id = {str(node.get("id")): node for node in raw_nodes if node.get("id") is not None}
        selected_node = node_by_id.get(str(selected_node_id))
        if selected_node:
            st.subheader("Selected node")
            st.json(selected_node)

if isinstance(meta, dict):
    with st.expander("Subgraph strategy metadata"):
        st.json(meta)

with st.expander("Raw response (debug)"):
    st.json(graph_payload)
