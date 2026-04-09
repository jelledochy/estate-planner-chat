"""LLM-as-judge evaluation of RAG retrieval quality."""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any

from openai import OpenAI

logger = logging.getLogger(__name__)

BACKEND_DIR = Path(__file__).resolve().parents[1]
EVALUATION_RESULTS_PATH = BACKEND_DIR / "data" / "evaluation"

RELEVANCE_JUDGE_PROMPT = """You are an expert judge evaluating if retrieved documents are relevant for answering a question.

Question: {question}

Retrieved documents (top-k results from RAG):
{retrieved_docs}

Evaluate each document's relevance:
1. Does it contain information needed to answer the question?
2. How relevant is the content (0-100)?
   - 90-100: Directly answers with key information
   - 70-89: Related with some useful information
   - 50-69: Partially related, missing key details
   - 30-49: Loosely related but not directly helpful
   - 0-29: Irrelevant or contradictory
3. Was the relevant document retrieved (yes/no)?

Respond in JSON:
{{
  "overall_relevance": 0-100,
  "found_answer": true/false,
  "document_scores": [
    {{"doc_id": "...", "relevance": 0-100, "reasoning": "..."}}
  ],
  "summary": "Brief summary of findings"
}}
"""


@dataclass
class RelevanceScore:
    """Score for a single Q&A pair."""

    question: str
    chunk_id: str
    top_k: int
    retrieved_doc_ids: list[str]
    overall_relevance: int
    found_answer: bool
    document_scores: list[dict[str, Any]]
    model_used: str
    retrieval_method: str  # "semantic", "keyword", "hybrid"
    usage: dict[str, int]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class RAGEvaluator:
    """Evaluate RAG retrieval using LLM-as-judge."""

    def __init__(self, judge_model: str = "gpt-4o"):
        self.client = OpenAI()
        self.judge_model = judge_model

    def evaluate_retrieval(
        self,
        question: str,
        chunk_id: str,
        retrieved_chunks: list[dict[str, Any]],
        retrieval_method: str = "hybrid",
        max_tokens: int = 500,
    ) -> RelevanceScore:
        """
        Evaluate if retrieved chunks are relevant for a question.

        Args:
            question: The question to evaluate
            chunk_id: ID of the chunk this question came from
            retrieved_chunks: List of dicts with keys: chunk_id, text, metadata
            retrieval_method: "semantic", "keyword", or "hybrid"
            max_tokens: Max tokens for judge response

        Returns:
            RelevanceScore with evaluation results
        """
        # Format retrieved docs
        doc_strings = []
        doc_ids = []
        for i, chunk in enumerate(retrieved_chunks, 1):
            doc_str = (
                f"[Doc {i}] (ID: {chunk.get('chunk_id', 'unknown')})\n{chunk.get('text', '')[:500]}"
            )
            doc_strings.append(doc_str)
            doc_ids.append(chunk.get("chunk_id", f"doc_{i}"))

        retrieved_docs_text = "\n\n".join(doc_strings)

        try:
            response = self.client.chat.completions.create(
                model=self.judge_model,
                messages=[
                    {
                        "role": "user",
                        "content": RELEVANCE_JUDGE_PROMPT.format(
                            question=question, retrieved_docs=retrieved_docs_text
                        ),
                    }
                ],
                temperature=0.0,  # Be deterministic for judging
                max_tokens=max_tokens,
                response_format={"type": "json_object"},
            )

            result = json.loads(response.choices[0].message.content)

            return RelevanceScore(
                question=question,
                chunk_id=chunk_id,
                top_k=len(retrieved_chunks),
                retrieved_doc_ids=doc_ids,
                overall_relevance=result.get("overall_relevance", 0),
                found_answer=result.get("found_answer", False),
                document_scores=result.get("document_scores", []),
                model_used=self.judge_model,
                retrieval_method=retrieval_method,
                usage={
                    "prompt_tokens": response.usage.prompt_tokens,
                    "completion_tokens": response.usage.completion_tokens,
                    "total_tokens": response.usage.total_tokens,
                },
            )
        except json.JSONDecodeError as e:
            logger.warning(f"Failed to parse judge response: {e}")
            return RelevanceScore(
                question=question,
                chunk_id=chunk_id,
                top_k=len(retrieved_chunks),
                retrieved_doc_ids=doc_ids,
                overall_relevance=0,
                found_answer=False,
                document_scores=[],
                model_used=self.judge_model,
                retrieval_method=retrieval_method,
                usage={},
            )
        except Exception as e:
            logger.error(f"Error during evaluation: {e}")
            return RelevanceScore(
                question=question,
                chunk_id=chunk_id,
                top_k=len(retrieved_chunks),
                retrieved_doc_ids=doc_ids,
                overall_relevance=0,
                found_answer=False,
                document_scores=[],
                model_used=self.judge_model,
                retrieval_method=retrieval_method,
                usage={},
            )

    def evaluate_batch(
        self,
        qa_pairs: list[dict[str, Any]],
        chunk_retriever,
        top_k: int = 5,
        retrieval_method: str = "hybrid",
    ) -> list[RelevanceScore]:
        """
        Evaluate a batch of Q&A pairs.

        Args:
            qa_pairs: List of dicts with keys: question, chunk_id
            chunk_retriever: Function that retrieves chunks given a query
            top_k: Number of results to retrieve for each query
            retrieval_method: "semantic", "keyword", or "hybrid"

        Returns:
            List of RelevanceScore objects
        """
        scores = []

        for i, qa in enumerate(qa_pairs):
            logger.info(f"Evaluating {i + 1}/{len(qa_pairs)}: {qa.get('question', '')[:50]}...")

            question = qa.get("question", "")
            chunk_id = qa.get("chunk_id", "")

            # Retrieve documents for this question
            try:
                retrieved_chunks = chunk_retriever(question, top_k=top_k)
                # Convert DocumentChunk objects to dicts if needed
                retrieved_list = []
                for chunk in retrieved_chunks:
                    if hasattr(chunk, "chunk_id"):
                        retrieved_list.append(
                            {
                                "chunk_id": chunk.chunk_id,
                                "text": chunk.text,
                                "metadata": chunk.metadata.model_dump()
                                if hasattr(chunk.metadata, "model_dump")
                                else {},
                            }
                        )
                    else:
                        retrieved_list.append(chunk)
            except Exception as e:
                logger.error(f"Retrieval failed: {e}")
                retrieved_list = []

            # Evaluate
            score = self.evaluate_retrieval(
                question=question,
                chunk_id=chunk_id,
                retrieved_chunks=retrieved_list,
                retrieval_method=retrieval_method,
            )
            scores.append(score)

        return scores

    def save_results(
        self, scores: list[RelevanceScore], output_path: Path | None = None, label: str = ""
    ) -> Path:
        """Save evaluation results to JSON."""
        output_path = output_path or (
            EVALUATION_RESULTS_PATH
            / f"eval_results_{self.judge_model}_{label}_{len(scores)}_samples.json"
        )
        output_path.parent.mkdir(parents=True, exist_ok=True)

        results = {
            "judge_model": self.judge_model,
            "num_samples": len(scores),
            "average_relevance": sum(s.overall_relevance for s in scores) / len(scores)
            if scores
            else 0,
            "found_answer_rate": sum(s.found_answer for s in scores) / len(scores) if scores else 0,
            "scores": [s.to_dict() for s in scores],
        }

        with open(output_path, "w") as f:
            json.dump(results, f, indent=2)

        logger.info(f"Results saved to {output_path}")
        return output_path

    def compute_metrics(self, scores: list[RelevanceScore]) -> dict[str, Any]:
        """Compute evaluation metrics."""
        if not scores:
            return {}

        relevances = [s.overall_relevance for s in scores]
        found_answers = [s.found_answer for s in scores]

        return {
            "num_samples": len(scores),
            "avg_relevance": sum(relevances) / len(relevances),
            "max_relevance": max(relevances),
            "min_relevance": min(relevances),
            "answer_found_rate": sum(found_answers) / len(found_answers),
            "high_quality_retrieval": sum(1 for r in relevances if r >= 70) / len(relevances),
        }
