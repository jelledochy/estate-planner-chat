from __future__ import annotations

import os
from typing import Any

import httpx
import streamlit as st
from streamlit_agraph import Config, Edge, Node, agraph

DEFAULT_API_BASE_URL = os.getenv("BACKEND_API_URL", "http://localhost:8000")

st.set_page_config(page_title="Estate Planner Chat", page_icon=":scroll:", layout="wide")

# ============================================================================
# Helper Functions
# ============================================================================


def post_chat_request(api_base_url: str, payload: dict[str, Any]) -> dict[str, Any]:
    url = f"{api_base_url.rstrip('/')}/api/chat"
    with httpx.Client(timeout=45.0) as client:
        response = client.post(url, json=payload)
        response.raise_for_status()
        return response.json()


def fetch_query_subgraph(api_base_url: str, payload: dict[str, Any]) -> dict[str, Any]:
    url = f"{api_base_url.rstrip('/')}/api/graph/subgraph"
    with httpx.Client(timeout=30.0) as client:
        response = client.post(url, json=payload)
        response.raise_for_status()
        return response.json()


def normalize_sources(raw_sources: list[dict[str, Any]]) -> list[dict[str, Any]]:
    sources: list[dict[str, Any]] = []
    for raw_source in raw_sources:
        if not isinstance(raw_source, dict):
            continue

        document_id = str(raw_source.get("document_id") or "").strip()
        if not document_id:
            continue

        page_numbers: list[int] = []
        for raw_page in raw_source.get("page_numbers") or []:
            try:
                page_number = int(raw_page)
            except (TypeError, ValueError):
                continue
            if page_number > 0 and page_number not in page_numbers:
                page_numbers.append(page_number)

        sources.append(
            {
                "document_id": document_id,
                "filename": str(raw_source.get("filename") or "").strip() or None,
                "document_type": str(raw_source.get("document_type") or "").strip() or None,
                "page_numbers": sorted(page_numbers),
                "excerpt": str(raw_source.get("excerpt") or "").strip() or None,
            }
        )

    return sources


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


def show_chat_error(exc: Exception) -> None:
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
            "Check that FastAPI is running and the API URL is correct."
        )
        return

    st.error(f"Unexpected error while sending chat request: {exc}")


def show_graph_error(exc: Exception) -> None:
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
            "Could not reach backend API. " "Check that FastAPI is running and API URL is correct."
        )
        return

    st.error(f"Unexpected error while loading graph: {exc}")


def render_sources(sources: list[dict[str, Any]]) -> None:
    if not sources:
        return

    with st.expander("📄 Sources"):
        for source in sources:
            line = source["document_id"]
            if source.get("page_numbers"):
                pages = ", ".join(str(page) for page in source["page_numbers"])
                line += f" - pages: {pages}"
            st.write(line)


def render_knowledge_graph(
    api_base_url: str,
    query: str,
    depth: int = 2,
    max_nodes: int = 80,
    max_seed_people: int = 3,
    max_seed_properties: int = 3,
) -> None:
    """Render the knowledge graph for a given query."""
    payload = {
        "query": query,
        "depth": depth,
        "max_nodes": max_nodes,
        "max_seed_people": max_seed_people,
        "max_seed_properties": max_seed_properties,
    }

    with st.spinner("Loading knowledge graph..."):
        try:
            graph_payload = fetch_query_subgraph(api_base_url, payload)
        except Exception as exc:
            show_graph_error(exc)
            return

    raw_nodes = graph_payload.get("nodes") or []
    raw_edges = graph_payload.get("edges") or []
    meta = graph_payload.get("meta")

    agraph_nodes = to_agraph_nodes(raw_nodes)
    agraph_edges = to_agraph_edges(raw_edges)

    st.write(f"**Nodes:** {len(agraph_nodes)} | **Edges:** {len(agraph_edges)}")

    if not agraph_nodes:
        st.warning("No nodes returned for this query.")
    else:
        config = Config(
            width=900,
            height=600,
            directed=True,
            physics=True,
            hierarchical=False,
        )
        selected_node_id = agraph(nodes=agraph_nodes, edges=agraph_edges, config=config)

        if selected_node_id:
            node_by_id = {
                str(node.get("id")): node for node in raw_nodes if node.get("id") is not None
            }
            selected_node = node_by_id.get(str(selected_node_id))
            if selected_node:
                st.subheader("Selected node details")
                st.json(selected_node)


# ============================================================================
# Initialize Session State
# ============================================================================

if "chat_messages" not in st.session_state:
    st.session_state["chat_messages"] = []

if "api_base_url" not in st.session_state:
    st.session_state["api_base_url"] = DEFAULT_API_BASE_URL

if "last_query" not in st.session_state:
    st.session_state["last_query"] = None


# ============================================================================
# Main UI
# ============================================================================

st.title("💬 Estate Planner Chat")

# API URL configuration (top-right or in sidebar)
api_base_url = st.session_state["api_base_url"]

_, col2 = st.columns([4, 1])

with col2:
    if st.button("🗑️ Clear Chat", use_container_width=True):
        st.session_state["chat_messages"] = []
        st.session_state["last_query"] = None
        st.rerun()

# Create tabs
tab_chat, tab_graph = st.tabs(["💬 Chat", "🔗 Knowledge Graph"])

# ============================================================================
# CHAT TAB
# ============================================================================

with tab_chat:
    # Display chat history
    for message in st.session_state["chat_messages"]:
        with st.chat_message(message["role"]):
            st.write(message["content"])

            if message["role"] == "assistant":
                confidence = message.get("confidence")
                if confidence is not None:
                    st.caption(f"⭐ Confidence: {confidence:.2f}")

                if message.get("is_uncertain") and message.get("uncertainty_message"):
                    st.warning(message["uncertainty_message"])

                render_sources(message.get("sources") or [])

    # Chat input
    prompt = st.chat_input("Ask a question about the estate documents...")
    if prompt:
        user_message = {"role": "user", "content": prompt}
        st.session_state["chat_messages"].append(user_message)

        with st.chat_message("user"):
            st.write(prompt)

        payload: dict[str, Any] = {
            "question": prompt,
            "top_k": 5,
        }

        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                try:
                    response = post_chat_request(api_base_url, payload)
                except Exception as exc:
                    show_chat_error(exc)
                    st.stop()

        assistant_content = str(response.get("answer") or "").strip() or "No answer returned."

        raw_confidence = response.get("confidence")
        try:
            confidence = float(raw_confidence)
        except (TypeError, ValueError):
            confidence = 0.0

        sources = normalize_sources(response.get("sources") or [])
        is_uncertain = bool(response.get("is_uncertain"))
        uncertainty_message = str(response.get("uncertainty_message") or "").strip() or None

        assistant_message = {
            "role": "assistant",
            "content": assistant_content,
            "confidence": confidence,
            "sources": sources,
            "is_uncertain": is_uncertain,
            "uncertainty_message": uncertainty_message,
            "original_query": prompt,
        }
        st.session_state["chat_messages"].append(assistant_message)
        st.session_state["last_query"] = prompt

        st.rerun()

# ============================================================================
# KNOWLEDGE GRAPH TAB
# ============================================================================

with tab_graph:
    st.subheader("Query Visualization")

    if st.session_state.get("last_query"):
        st.info(
            f"📍 Auto-loaded from last chat query: **{st.session_state['last_query'][:100]}...**"
        )

        if st.button("🔄 Refresh Graph", use_container_width=True):
            render_knowledge_graph(
                api_base_url,
                st.session_state["last_query"],
                depth=2,
                max_nodes=80,
                max_seed_people=3,
                max_seed_properties=3,
            )
    else:
        st.info("💡 Ask a question in the Chat tab first to visualize its knowledge graph.")
