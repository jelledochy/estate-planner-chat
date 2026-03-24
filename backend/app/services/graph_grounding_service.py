from __future__ import annotations

from pathlib import Path
from typing import Any

import chromadb
from sentence_transformers import SentenceTransformer

from app.services.rag_service import EMBEDDING_MODEL_NAME

BACKEND_DIR = Path(__file__).resolve().parents[2]
DEFAULT_CHROMA_PATH = BACKEND_DIR / "data" / "chroma_db"
DEFAULT_COLLECTION_NAME = "estate_graph_nodes"

DEFAULT_SEED_NODE_COUNT = 6
DEFAULT_MAX_GROUNDING_NODES = 8
DEFAULT_MAX_GROUNDING_EDGES = 12


class GraphGroundingService:
    """Chroma-backed node retrieval and grounding payload builder for chat."""

    def __init__(
        self,
        *,
        chroma_path: str | Path = DEFAULT_CHROMA_PATH,
        collection_name: str = DEFAULT_COLLECTION_NAME,
        embedding_model_name: str = EMBEDDING_MODEL_NAME,
    ) -> None:
        self.chroma_path = Path(chroma_path)
        self.collection_name = collection_name
        self.embedding_model_name = embedding_model_name

        self.chroma_path.mkdir(parents=True, exist_ok=True)
        self._client = chromadb.PersistentClient(path=str(self.chroma_path))
        self._collection = self._client.get_or_create_collection(name=self.collection_name)
        self._embedding_model = SentenceTransformer(self.embedding_model_name)

    def index_graph_nodes(
        self,
        nodes: list[dict[str, Any]],
        *,
        batch_size: int = 128,
    ) -> dict[str, int]:
        cleaned_nodes = [node for node in nodes if isinstance(node, dict) and node.get("id")]
        if not cleaned_nodes:
            return {"indexed": 0, "failed": 0}

        safe_batch_size = max(1, int(batch_size))
        indexed = 0
        failed = 0

        for start in range(0, len(cleaned_nodes), safe_batch_size):
            batch = cleaned_nodes[start : start + safe_batch_size]
            ids = [str(node.get("id") or "").strip() for node in batch]
            docs = [self._node_text(node) for node in batch]
            metadatas = [self._node_metadata(node) for node in batch]

            valid_rows: list[tuple[str, str, dict[str, Any]]] = []
            for row_id, row_doc, row_meta in zip(ids, docs, metadatas, strict=False):
                if not row_id:
                    failed += 1
                    continue
                valid_rows.append((row_id, row_doc, row_meta))

            if not valid_rows:
                continue

            valid_ids = [row[0] for row in valid_rows]
            valid_docs = [row[1] for row in valid_rows]
            valid_metadatas = [row[2] for row in valid_rows]

            try:
                embeddings = self._embedding_model.encode(
                    valid_docs,
                    batch_size=min(safe_batch_size, 64),
                    show_progress_bar=False,
                    normalize_embeddings=True,
                )
                if hasattr(embeddings, "tolist"):
                    embeddings = embeddings.tolist()

                self._collection.upsert(
                    ids=valid_ids,
                    documents=valid_docs,
                    metadatas=valid_metadatas,
                    embeddings=embeddings,
                )
                indexed += len(valid_ids)
            except Exception:
                failed += len(valid_ids)

        return {"indexed": indexed, "failed": failed}

    def retrieve_seed_nodes(
        self,
        *,
        query: str,
        top_k: int = DEFAULT_SEED_NODE_COUNT,
    ) -> list[dict[str, Any]]:
        query_text = str(query or "").strip()
        if not query_text:
            return []

        safe_top_k = max(1, int(top_k))
        if self._collection.count() == 0:
            return []

        query_vector = self._embedding_model.encode(query_text, normalize_embeddings=True)
        if hasattr(query_vector, "tolist"):
            query_vector = query_vector.tolist()

        result = self._collection.query(
            query_embeddings=[query_vector],
            n_results=safe_top_k,
            include=["metadatas", "distances"],
        )

        ids = (result.get("ids") or [[]])[0]
        metadatas = (result.get("metadatas") or [[]])[0]
        distances = (result.get("distances") or [[]])[0]

        seeds: list[dict[str, Any]] = []
        for node_id, metadata, distance in zip(ids, metadatas, distances, strict=False):
            clean_id = str(node_id or "").strip()
            if not clean_id:
                continue

            md = metadata if isinstance(metadata, dict) else {}
            score = self._distance_to_score(distance)
            seeds.append(
                {
                    "id": clean_id,
                    "label": str(md.get("label") or clean_id),
                    "type": str(md.get("node_type") or "Node"),
                    "score": round(score, 4),
                    "distance": round(float(distance), 6)
                    if isinstance(distance, int | float)
                    else None,
                    "document_id": str(md.get("document_id") or "").strip() or None,
                }
            )

        return seeds

    def build_subgraph_meta(
        self,
        *,
        seed_nodes: list[dict[str, Any]],
        retrieval_depth: int,
    ) -> dict[str, Any]:
        return {
            "strategy": "embedding_graph_retrieval_chroma",
            "matched_people": [],
            "matched_properties": [],
            "matched_document_ids": [],
            "relationship_type": None,
            "seed_node_ids": [str(item.get("id") or "") for item in seed_nodes if item.get("id")],
            "seed_nodes": [
                {
                    "id": str(item.get("id") or ""),
                    "label": str(item.get("label") or item.get("id") or ""),
                    "type": str(item.get("type") or "Node"),
                    "score": item.get("score"),
                }
                for item in seed_nodes
                if item.get("id")
            ],
            "retrieval_depth": int(retrieval_depth),
        }

    def build_grounding_from_seed_nodes(
        self,
        *,
        seed_nodes: list[dict[str, Any]],
        subgraph_payload: dict[str, Any] | None,
        max_grounding_nodes: int = DEFAULT_MAX_GROUNDING_NODES,
        max_grounding_edges: int = DEFAULT_MAX_GROUNDING_EDGES,
    ) -> dict[str, Any]:
        safe_grounding_nodes = max(1, int(max_grounding_nodes))
        safe_grounding_edges = max(1, int(max_grounding_edges))

        graph = subgraph_payload or {"nodes": [], "edges": []}
        subgraph_nodes = [node for node in (graph.get("nodes") or []) if isinstance(node, dict)]
        subgraph_edges = [edge for edge in (graph.get("edges") or []) if isinstance(edge, dict)]

        subgraph_node_ids = {
            str(node.get("id") or "").strip() for node in subgraph_nodes if node.get("id")
        }

        top_nodes = [
            self._normalize_seed(seed)
            for seed in seed_nodes
            if str(seed.get("id") or "").strip() in subgraph_node_ids
        ][:safe_grounding_nodes]

        focused_edges = self._collect_focused_edges(
            edges=subgraph_edges,
            focus_node_ids={str(item["id"]) for item in top_nodes},
            max_edges=safe_grounding_edges,
        )

        return {
            "embedding_model": self.embedding_model_name,
            "ranking_method": "chroma_dense_vector_ann",
            "top_nodes": top_nodes,
            "focused_edges": focused_edges,
            "subgraph_node_count": len(subgraph_nodes),
            "subgraph_edge_count": len(subgraph_edges),
        }

    @staticmethod
    def _distance_to_score(distance: Any) -> float:
        if not isinstance(distance, int | float):
            return 0.0
        # Higher is better. Works for L2/cosine distances as a monotonic transform.
        return 1.0 / (1.0 + max(float(distance), 0.0))

    @staticmethod
    def _normalize_seed(seed: dict[str, Any]) -> dict[str, Any]:
        return {
            "id": str(seed.get("id") or ""),
            "label": str(seed.get("label") or seed.get("id") or ""),
            "type": str(seed.get("type") or "Node"),
            "score": round(float(seed.get("score") or 0.0), 4),
            "document_id": str(seed.get("document_id") or "").strip() or None,
        }

    @staticmethod
    def _node_text(node: dict[str, Any]) -> str:
        label = str(node.get("label") or "").strip()
        node_type = str(node.get("type") or "Node").strip()
        properties = node.get("properties") if isinstance(node.get("properties"), dict) else {}

        parts = [node_type, label]
        for key in ("name", "address", "document_id", "type", "date", "amount"):
            value = properties.get(key)
            if value in (None, "", [], {}):
                continue
            parts.append(f"{key}:{value}")
        return " | ".join(part for part in parts if part)

    def _node_metadata(self, node: dict[str, Any]) -> dict[str, str]:
        node_id = str(node.get("id") or "").strip()
        node_type = str(node.get("type") or "Node")
        label = str(node.get("label") or node_id)
        document_id = self._document_id_from_node(node)

        payload = {
            "node_id": node_id,
            "node_type": node_type,
            "label": label,
        }
        if document_id:
            payload["document_id"] = document_id

        return payload

    @staticmethod
    def _document_id_from_node(node: dict[str, Any]) -> str | None:
        properties = node.get("properties") if isinstance(node.get("properties"), dict) else {}
        document_id = str(properties.get("document_id") or "").strip()
        if document_id:
            return document_id

        node_id = str(node.get("id") or "").strip()
        prefix = "document:"
        if node_id.casefold().startswith(prefix):
            extracted = node_id[len(prefix) :].strip()
            return extracted or None
        return None

    @staticmethod
    def _collect_focused_edges(
        *,
        edges: list[dict[str, Any]],
        focus_node_ids: set[str],
        max_edges: int,
    ) -> list[dict[str, str]]:
        if not focus_node_ids:
            return []

        focused: list[dict[str, str]] = []
        for edge in edges:
            source = str(edge.get("source") or "").strip()
            target = str(edge.get("target") or "").strip()
            if not source or not target:
                continue
            if source not in focus_node_ids and target not in focus_node_ids:
                continue

            focused.append(
                {
                    "source": source,
                    "target": target,
                    "label": str(edge.get("label") or edge.get("type") or "RELATED_TO"),
                }
            )
            if len(focused) >= max_edges:
                break

        return focused

    def clear_index(self) -> None:
        """Utility for full refresh runs in preprocessing."""
        try:
            self._client.delete_collection(self.collection_name)
        except Exception:
            pass
        self._collection = self._client.get_or_create_collection(name=self.collection_name)
