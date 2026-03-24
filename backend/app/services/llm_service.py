from __future__ import annotations

import json
import logging
import os
import re
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from openai import OpenAI
from pydantic import ValidationError

from app.models.chat import ChatRequest, ChatResponse, SourceDocument, StructuredAnswer
from app.models.documents import DocumentChunk

logger = logging.getLogger(__name__)

ENV_PATH = Path(__file__).resolve().parents[3] / ".env"
load_dotenv(dotenv_path=ENV_PATH, override=True)

UNCERTAINTY_MESSAGE = (
    "This answer is AI-generated and may be uncertain because it could not be fully validated."
)
DEFAULT_OPENAI_MODEL = "gpt-4o-mini"
MAX_CONTEXT_CHUNKS = 6
MAX_CHUNK_CHARS = 1200
MAX_CONTEXT_GROUNDED_NODES = 8
MAX_CONTEXT_GROUNDED_EDGES = 10
SENTENCE_SPLIT_PATTERN = re.compile(r"(?<=[.!?])\s+")


class LLMService:
    def __init__(self) -> None:
        self.model_name = os.getenv("OPENAI_CHAT_MODEL", DEFAULT_OPENAI_MODEL)

        self._api_key = (os.getenv("OPENAI_API_KEY") or "").strip()
        if not self._api_key:
            logger.warning("OPENAI_API_KEY is not set. Falling back to extractive summaries.")
        self._client = OpenAI(api_key=self._api_key, timeout=30.0) if self._api_key else None

    def validate_request(self, payload: dict) -> ChatRequest:
        return ChatRequest.model_validate(payload)

    def validate_structured_output(self, raw_output: str) -> tuple[StructuredAnswer | None, bool]:
        try:
            data = json.loads(raw_output)
            structured_answer = StructuredAnswer.model_validate(data)
            return structured_answer, False
        except (json.JSONDecodeError, ValidationError):
            return None, True

    def generate_answer(
        self,
        *,
        question: str,
        chunks: list[DocumentChunk],
        grounding: dict[str, Any] | None = None,
    ) -> tuple[str, bool]:
        """Return natural-language answer and uncertainty flag."""
        if not chunks:
            return "I couldn't find enough supporting text in the indexed documents.", True

        if self._client is None:
            return self._fallback_answer(chunks), True

        evidence = self._format_evidence(chunks)
        grounding_context = self._format_grounding_context(grounding)

        system_prompt = (
            "You are an estate-planning assistant. "
            "Answer in a natural conversational style (not a raw chunk dump). "
            "Use only the provided evidence snippets and grounding context. "
            "Do not invent names, amounts, dates, or properties. "
            "If evidence is incomplete, say what is unknown clearly."
        )
        user_prompt = (
            f"User question:\n{question.strip()}\n\n"
            "Evidence snippets:\n"
            f"{evidence}\n\n"
            f"{grounding_context}\n\n"
            "Write a concise answer (about 3-7 sentences)."
        )

        try:
            completion = self._client.chat.completions.create(
                model=self.model_name,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                temperature=0.2,
            )
        except Exception:  # noqa: BLE001
            logger.exception("OpenAI answer generation failed; falling back to extractive summary")
            return self._fallback_answer(chunks), True

        answer = self._extract_answer_text(completion)
        if not answer:
            return self._fallback_answer(chunks), True

        return answer, False

    def build_response(
        self,
        *,
        answer_text: str,
        raw_structured_output: str | None = None,
        sources: list[SourceDocument | dict] | None = None,
        grounding: dict[str, Any] | None = None,
        grounding_subgraph: dict[str, Any] | None = None,
        is_uncertain: bool = False,
    ) -> ChatResponse:
        structured_answer = None
        structured_uncertain = False

        if raw_structured_output:
            structured_answer, structured_uncertain = self.validate_structured_output(
                raw_structured_output
            )

        final_uncertainty = is_uncertain or structured_uncertain

        normalized_answer = answer_text.strip() or UNCERTAINTY_MESSAGE

        return ChatResponse(
            answer=normalized_answer,
            sources=sources or [],
            structured_answer=structured_answer,
            grounding=grounding,
            grounding_subgraph=grounding_subgraph,
            is_uncertain=final_uncertainty,
            uncertainty_message=UNCERTAINTY_MESSAGE if final_uncertainty else None,
        )

    def _format_evidence(self, chunks: list[DocumentChunk]) -> str:
        lines: list[str] = []
        for index, chunk in enumerate(chunks[:MAX_CONTEXT_CHUNKS], start=1):
            page_numbers = ", ".join(str(p) for p in chunk.metadata.page_numbers) or "-"
            text = self._normalize_text(chunk.text)
            if len(text) > MAX_CHUNK_CHARS:
                text = text[: MAX_CHUNK_CHARS - 3].rstrip() + "..."

            lines.append(
                f"[{index}] doc_id={chunk.metadata.document_id}; "
                f"doc_type={chunk.metadata.document_type}; pages={page_numbers}\n{text}"
            )

        return "\n\n".join(lines)

    def _format_grounding_context(self, grounding: dict[str, Any] | None) -> str:
        if not isinstance(grounding, dict):
            return "Knowledge-subgraph grounding: unavailable"

        top_nodes = (
            grounding.get("top_nodes") if isinstance(grounding.get("top_nodes"), list) else []
        )
        focused_edges = (
            grounding.get("focused_edges")
            if isinstance(grounding.get("focused_edges"), list)
            else []
        )

        node_lines: list[str] = []
        for index, raw_node in enumerate(top_nodes[:MAX_CONTEXT_GROUNDED_NODES], start=1):
            if not isinstance(raw_node, dict):
                continue
            label = str(raw_node.get("label") or raw_node.get("id") or "unknown").strip()
            node_type = str(raw_node.get("type") or "Node").strip()
            score = raw_node.get("score")
            doc_id = str(raw_node.get("document_id") or "").strip() or "-"
            if isinstance(score, int | float):
                score_text = f"{float(score):.3f}"
            else:
                score_text = "-"
            node_lines.append(
                f"[{index}] node={label}; type={node_type}; score={score_text}; doc_id={doc_id}"
            )

        edge_lines: list[str] = []
        for raw_edge in focused_edges[:MAX_CONTEXT_GROUNDED_EDGES]:
            if not isinstance(raw_edge, dict):
                continue
            source = str(raw_edge.get("source") or "").strip()
            target = str(raw_edge.get("target") or "").strip()
            relation = str(raw_edge.get("label") or "RELATED_TO").strip()
            if source and target:
                edge_lines.append(f"{source} -[{relation}]-> {target}")

        embedding_model = str(grounding.get("embedding_model") or "").strip() or "unknown"
        ranking_method = str(grounding.get("ranking_method") or "").strip() or "unknown"

        sections = [
            "Knowledge-subgraph grounding:",
            f"embedding_model={embedding_model}; ranking_method={ranking_method}",
            "Top grounded nodes:",
            "\n".join(node_lines) if node_lines else "none",
            "Focused edges:",
            "\n".join(edge_lines) if edge_lines else "none",
        ]
        return "\n".join(sections)

    @staticmethod
    def _extract_answer_text(completion: Any) -> str:
        choices = getattr(completion, "choices", None) or []
        if not choices:
            return ""

        first_choice = choices[0]
        message = getattr(first_choice, "message", None)
        if message is None:
            return ""

        content = getattr(message, "content", None)
        if isinstance(content, str):
            return content.strip()
        return ""

    def _fallback_answer(self, chunks: list[DocumentChunk]) -> str:
        snippets: list[str] = []
        for chunk in chunks[:2]:
            text = self._normalize_text(chunk.text)
            sentence = self._first_sentence(text)
            if sentence:
                snippets.append(sentence)

        if not snippets:
            return "I found relevant documents, but I could not generate a reliable summary."

        if len(snippets) == 1:
            return f"From the retrieved evidence: {snippets[0]}"

        return f"From the retrieved evidence: {snippets[0]} Also, {snippets[1]}"

    @staticmethod
    def _first_sentence(text: str) -> str:
        if not text:
            return ""
        parts = SENTENCE_SPLIT_PATTERN.split(text.strip())
        if not parts:
            return ""
        sentence = parts[0].strip()
        if len(sentence) > 260:
            return sentence[:257].rstrip() + "..."
        return sentence

    @staticmethod
    def _normalize_text(text: str) -> str:
        return " ".join((text or "").split())
