from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import chromadb
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer

from app.models.documents import ChunkMetadata, DocumentChunk

BACKEND_DIR = Path(__file__).resolve().parents[2]
CHROMA_PATH = BACKEND_DIR / "data" / "chroma_db"
COLLECTION_NAME = "estate_documents"
EMBEDDING_MODEL_NAME = "paraphrase-multilingual-MiniLM-L12-v2"

CHUNK_INDEX_PATTERN = re.compile(r"-c(?P<chunk_index>\d+)$")
DOCUMENT_ID_PATTERN = re.compile(r"^(?P<document_id>.+)-p\d+-c\d+$")

PERSON_QUERY_MARKERS = (
    "who",
    "whom",
    "which person",
    "which people",
    "what person",
    "what people",
    "person",
    "people",
    "name",
    "names",
)

NON_PERSON_NAME_MARKERS = (
    "the donor",
    "the donors",
    "the donee",
    "the parties",
    "the party",
    "insert",
    "loan amount",
    "secured property",
    "authorized signatory",
    "prior donations",
    "euros",
)


class RAGService:
    """RAG search with hybrid retrieval: semantic search + BM25 keyword matching."""

    def __init__(
        self,
        *,
        chroma_path: str | Path = CHROMA_PATH,
        collection_name: str = COLLECTION_NAME,
        embedding_model_name: str = EMBEDDING_MODEL_NAME,
    ) -> None:
        self.chroma_path = Path(chroma_path)
        self.collection_name = collection_name
        self.embedding_model_name = embedding_model_name

        self._client = chromadb.PersistentClient(path=str(self.chroma_path))
        self._collection = self._client.get_or_create_collection(name=self.collection_name)
        self._embedding_model = SentenceTransformer(self.embedding_model_name)

        # Initialize BM25 index from existing collection
        self._bm25_index, self._bm25_chunks = self._build_bm25_index()

    def search(
        self,
        query: str,
        top_k: int = 5,
        filters: dict[str, Any] | Any | None = None,
        use_hybrid: bool = True,
        alpha: float = 0.5,
    ) -> list[DocumentChunk]:
        """
        Hybrid search combining semantic embeddings and BM25 keyword matching.

        Args:
            query: The search query
            top_k: Number of results to return
            filters: Metadata filters (document type, ID, person names)
            use_hybrid: Use hybrid search (semantic + BM25). If False, uses semantic only.
            alpha: Weight for hybrid scoring (0-1). Higher = more semantic weight.
        """
        query_text = query.strip()
        if not query_text:
            return []
        if top_k < 1:
            raise ValueError("top_k must be >= 1")

        where, person_names_filter = self._build_chroma_where(filters)
        is_person_query = self._is_person_query(query_text)

        if person_names_filter or is_person_query:
            n_results = min(max(top_k * 3, top_k), 100)
        else:
            n_results = top_k

        # Get semantic results
        query_embedding = self._encode_query(query_text)
        raw_result = self._collection.query(
            query_embeddings=[query_embedding],
            n_results=n_results,
            where=where or None,
            include=["documents", "metadatas"],
        )
        semantic_chunks = self._deserialize_chunks(raw_result)

        # Optionally combine with BM25 results
        if use_hybrid:
            bm25_chunks = self._search_bm25(query_text, top_k=n_results, filters=filters)
            chunks = self._merge_hybrid_results(
                semantic_chunks, bm25_chunks, alpha=alpha, top_k=n_results
            )
        else:
            chunks = semantic_chunks

        if person_names_filter:
            wanted = {name.casefold() for name in person_names_filter}
            chunks = [
                chunk
                for chunk in chunks
                if any(name.casefold() in wanted for name in chunk.metadata.person_names_mentioned)
            ]

        if is_person_query:
            with_names = [chunk for chunk in chunks if self._has_real_person_name(chunk)]
            without_names = [chunk for chunk in chunks if not self._has_real_person_name(chunk)]
            chunks = with_names + without_names

        return chunks[:top_k]

    def _encode_query(self, query: str) -> list[float]:
        embedding = self._embedding_model.encode(query, normalize_embeddings=True)
        if hasattr(embedding, "tolist"):
            return embedding.tolist()
        return list(embedding)

    def _build_bm25_index(self) -> tuple[BM25Okapi | None, dict[str, DocumentChunk]]:
        """Build BM25 index from entire collection."""
        try:
            all_result = self._collection.get(include=["documents", "metadatas"])
            chunks = self._deserialize_chunks(
                {
                    "ids": [all_result.get("ids", [])],
                    "documents": [all_result.get("documents", [])],
                    "metadatas": [all_result.get("metadatas", [])],
                }
            )

            if not chunks:
                return None, {}

            # Tokenize documents for BM25
            tokenized_docs = [self._tokenize(chunk.text) for chunk in chunks]
            bm25 = BM25Okapi(tokenized_docs)

            # Map chunk_id to chunk for quick lookup
            chunks_by_id = {chunk.chunk_id: chunk for chunk in chunks}

            return bm25, chunks_by_id
        except Exception:
            # If BM25 fails to build, return None - system will fall back to semantic only
            return None, {}

    def _search_bm25(
        self, query: str, top_k: int = 5, filters: dict[str, Any] | Any | None = None
    ) -> list[DocumentChunk]:
        """Search using BM25 keyword matching."""
        if self._bm25_index is None or not self._bm25_chunks:
            return []

        tokenized_query = self._tokenize(query)
        scores = self._bm25_index.get_scores(tokenized_query)

        # Get top indices by BM25 score
        if len(scores) == 0:
            return []

        ranked_indices = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:top_k]

        # Reconstruct chunk list with scores for later merging
        result_chunks = []
        chunk_ids = list(self._bm25_chunks.keys())

        for idx in ranked_indices:
            if idx < len(chunk_ids):
                chunk_id = chunk_ids[idx]
                chunk = self._bm25_chunks[chunk_id]
                result_chunks.append((chunk, scores[idx]))

        # Apply filters if needed
        filter_where, _ = self._build_chroma_where(filters)
        if filter_where:
            filtered = []
            for chunk, score in result_chunks:
                if self._chunk_matches_filters(chunk, filter_where):
                    filtered.append((chunk, score))
            result_chunks = filtered

        return [chunk for chunk, _ in result_chunks]

    def _merge_hybrid_results(
        self,
        semantic_chunks: list[DocumentChunk],
        bm25_chunks: list[DocumentChunk],
        alpha: float = 0.5,
        top_k: int = 5,
    ) -> list[DocumentChunk]:
        """
        Merge semantic and BM25 results using reciprocal rank fusion (RRF).

        Args:
            semantic_chunks: Results from semantic search
            bm25_chunks: Results from BM25 search
            alpha: Weight for semantic search (0-1). BM25 weight = 1 - alpha.
            top_k: Number of results to return
        """
        # Build rank scores using RRF with weighting
        score_map: dict[str, float] = {}

        # Score from semantic search
        for rank, chunk in enumerate(semantic_chunks):
            rrf_score = (alpha * 1.0) / (60 + rank)
            score_map[chunk.chunk_id] = score_map.get(chunk.chunk_id, 0) + rrf_score

        # Score from BM25 search
        for rank, chunk in enumerate(bm25_chunks):
            rrf_score = ((1 - alpha) * 1.0) / (60 + rank)
            score_map[chunk.chunk_id] = score_map.get(chunk.chunk_id, 0) + rrf_score

        # Combine unique chunks and sort by combined score
        chunk_map = {chunk.chunk_id: chunk for chunk in semantic_chunks + bm25_chunks}
        merged = sorted(
            [chunk_map[cid] for cid in score_map.keys()],
            key=lambda c: score_map[c.chunk_id],
            reverse=True,
        )

        return merged[:top_k]

    def _tokenize(self, text: str) -> list[str]:
        """Simple tokenization for BM25."""
        # Convert to lowercase and split on whitespace and punctuation
        text_lower = text.lower()
        # Simple split: remove common punctuation
        import string

        translator = str.maketrans("", "", string.punctuation.replace("-", ""))
        text_clean = text_lower.translate(translator)
        return text_clean.split()

    def _chunk_matches_filters(self, chunk: DocumentChunk, where_filters: dict[str, Any]) -> bool:
        """Check if a chunk matches the Chroma where filters."""
        if not where_filters:
            return True

        # Handle $and clause
        if "$and" in where_filters:
            return all(
                self._chunk_matches_filters(chunk, clause) for clause in where_filters["$and"]
            )

        # Handle document_type filter
        if "document_type" in where_filters:
            filter_value = where_filters["document_type"]
            if isinstance(filter_value, dict) and "$in" in filter_value:
                return chunk.metadata.document_type in filter_value["$in"]

        # Handle document_id filter
        if "document_id" in where_filters:
            filter_value = where_filters["document_id"]
            if isinstance(filter_value, dict) and "$in" in filter_value:
                return chunk.metadata.document_id in filter_value["$in"]

        return True

    def _build_chroma_where(
        self, filters: dict[str, Any] | Any | None
    ) -> tuple[dict[str, Any], list[str]]:
        if filters is None:
            return {}, []

        if hasattr(filters, "model_dump"):
            normalized_filters = filters.model_dump(exclude_none=True)
        elif isinstance(filters, dict):
            normalized_filters = dict(filters)
        else:
            return {}, []

        clauses: list[dict[str, Any]] = []

        document_types = self._normalize_string_list(
            normalized_filters.get("document_types") or normalized_filters.get("document_type")
        )
        if document_types:
            clauses.append({"document_type": {"$in": document_types}})

        document_ids = self._normalize_string_list(
            normalized_filters.get("document_ids") or normalized_filters.get("document_id")
        )
        if document_ids:
            clauses.append({"document_id": {"$in": document_ids}})

        if not clauses:
            where: dict[str, Any] = {}
        elif len(clauses) == 1:
            where = clauses[0]
        else:
            where = {"$and": clauses}

        person_names_filter = self._normalize_string_list(
            normalized_filters.get("person_names")
            or normalized_filters.get("person_names_mentioned")
        )

        return where, person_names_filter

    def _deserialize_chunks(self, query_result: dict[str, Any]) -> list[DocumentChunk]:
        ids = (query_result.get("ids") or [[]])[0]
        documents = (query_result.get("documents") or [[]])[0]
        metadatas = (query_result.get("metadatas") or [[]])[0]

        chunks: list[DocumentChunk] = []
        for index, chunk_id_raw in enumerate(ids):
            chunk_id = str(chunk_id_raw)
            text = str(documents[index]) if index < len(documents) and documents[index] else ""
            if not text:
                continue

            raw_metadata = metadatas[index] if index < len(metadatas) and metadatas[index] else {}
            metadata = self._build_chunk_metadata(chunk_id, raw_metadata, fallback_index=index)

            chunks.append(
                DocumentChunk(
                    chunk_id=chunk_id,
                    embedding_id=chunk_id,
                    text=text,
                    metadata=metadata,
                )
            )

        return chunks

    def _build_chunk_metadata(
        self,
        chunk_id: str,
        raw_metadata: dict[str, Any],
        *,
        fallback_index: int,
    ) -> ChunkMetadata:
        document_id = str(
            raw_metadata.get("document_id") or self._document_id_from_chunk_id(chunk_id)
        )
        document_type = str(raw_metadata.get("document_type") or "unknown")
        page_number = self._coerce_int(raw_metadata.get("page_number"), default=0)
        chunk_index = self._chunk_index_from_chunk_id(chunk_id, fallback=fallback_index)
        person_names_mentioned = self._deserialize_person_names(
            raw_metadata.get("person_names_mentioned")
        )

        return ChunkMetadata(
            document_id=document_id,
            document_type=document_type,
            chunk_index=chunk_index,
            page_numbers=[page_number] if page_number > 0 else [],
            person_names_mentioned=person_names_mentioned,
        )

    @staticmethod
    def _normalize_string_list(value: Any) -> list[str]:
        if value is None:
            return []
        if isinstance(value, str):
            normalized = value.strip()
            return [normalized] if normalized else []

        values = value if isinstance(value, list) else [value]
        return [str(item).strip() for item in values if str(item).strip()]

    @staticmethod
    def _deserialize_person_names(value: Any) -> list[str]:
        if value is None:
            return []
        if isinstance(value, list):
            return [str(item).strip() for item in value if str(item).strip()]
        if isinstance(value, str):
            stripped = value.strip()
            if not stripped:
                return []
            try:
                parsed = json.loads(stripped)
            except json.JSONDecodeError:
                return [name.strip() for name in stripped.split(",") if name.strip()]
            if isinstance(parsed, list):
                return [str(item).strip() for item in parsed if str(item).strip()]
        return []

    @staticmethod
    def _is_person_query(query: str) -> bool:
        query_lower = query.casefold()
        return any(marker in query_lower for marker in PERSON_QUERY_MARKERS)

    @staticmethod
    def _has_real_person_name(chunk: DocumentChunk) -> bool:
        for raw_name in chunk.metadata.person_names_mentioned:
            name = raw_name.strip()
            if not name:
                continue
            lowered = name.casefold()
            if any(marker in lowered for marker in NON_PERSON_NAME_MARKERS):
                continue
            return True
        return False

    @staticmethod
    def _coerce_int(value: Any, *, default: int) -> int:
        try:
            return int(value)
        except (TypeError, ValueError):
            return default

    @staticmethod
    def _chunk_index_from_chunk_id(chunk_id: str, *, fallback: int) -> int:
        match = CHUNK_INDEX_PATTERN.search(chunk_id)
        if not match:
            return fallback
        return int(match.group("chunk_index"))

    @staticmethod
    def _document_id_from_chunk_id(chunk_id: str) -> str:
        match = DOCUMENT_ID_PATTERN.match(chunk_id)
        if not match:
            return chunk_id
        return match.group("document_id")
