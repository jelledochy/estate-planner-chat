"""Generate synthetic questions and ground truth from document chunks."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

from openai import OpenAI

logger = logging.getLogger(__name__)

BACKEND_DIR = Path(__file__).resolve().parents[1]
EVALUATION_DATA_PATH = BACKEND_DIR / "data" / "evaluation"
GROUND_TRUTH_PATH = EVALUATION_DATA_PATH / "ground_truth.json"

QUESTION_GENERATION_PROMPT = """You are an expert at generating comprehensive questions based on document chunks.

Given the following document chunk, generate exactly 5 realistic and varied questions that can be answered using ONLY the information in this chunk.

Requirements:
- Questions should be specific and answerable from the chunk
- Vary question types: factual, who/what/when/where, how, and comparative
- Each question should require understanding the chunk content
- For legal/estate documents, focus on parties, dates, amounts, document type, and key terms

Document chunk:
{chunk_text}

Respond in JSON format:
{{
  "questions": [
    {{"question": "...", "expected_answer_snippet": "..."}},
    ...
  ]
}}

where expected_answer_snippet is a key phrase from the chunk that answers the question.
"""

QUESTION_VALIDATION_PROMPT = """You are evaluating if a document chunk contains information relevant to answer a question.

Question: {question}

Document chunk provided for RAG retrieval:
{chunk_text}

Evaluate:
1. Does the chunk contain information to answer the question?
2. How relevant is it (0-100 scale)?
3. Any missing information needed?

Respond in JSON:
{{
  "contains_answer": true/false,
  "relevance_score": 0-100,
  "reasoning": "...",
  "missing_info": "..." or null
}}
"""


class GroundTruthGenerator:
    """Generate synthetic Q&A pairs from document chunks."""

    def __init__(self, model: str = "gpt-4o-mini"):
        self.client = OpenAI()
        self.model = model

    def generate_questions_for_chunk(
        self, chunk_id: str, chunk_text: str, max_tokens: int = 500
    ) -> dict[str, Any]:
        """Generate 5 questions for a document chunk."""
        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {
                        "role": "user",
                        "content": QUESTION_GENERATION_PROMPT.format(chunk_text=chunk_text),
                    }
                ],
                temperature=0.7,
                max_tokens=max_tokens,
                response_format={"type": "json_object"},
            )

            result = json.loads(response.choices[0].message.content)
            return {
                "chunk_id": chunk_id,
                "chunk_text": chunk_text,
                "questions": result.get("questions", []),
                "model": self.model,
                "usage": {
                    "prompt_tokens": response.usage.prompt_tokens,
                    "completion_tokens": response.usage.completion_tokens,
                    "total_tokens": response.usage.total_tokens,
                },
            }
        except json.JSONDecodeError as e:
            logger.error(f"Failed to parse JSON for chunk {chunk_id}: {e}")
            return {
                "chunk_id": chunk_id,
                "chunk_text": chunk_text,
                "questions": [],
                "error": "JSON parsing failed",
            }
        except Exception as e:
            logger.error(f"Error generating questions for chunk {chunk_id}: {e}")
            return {
                "chunk_id": chunk_id,
                "chunk_text": chunk_text,
                "questions": [],
                "error": str(e),
            }

    def generate_ground_truth_from_collection(
        self,
        chunks: list[dict[str, Any]],
        output_path: Path | None = None,
        sample_size: int | None = None,
    ) -> Path:
        """
        Generate ground truth Q&A pairs from collection of chunks.

        Args:
            chunks: List of chunks with 'chunk_id' and 'text' keys
            output_path: Where to save ground truth JSON
            sample_size: If set, only process first N chunks for testing

        Returns:
            Path to generated ground truth file
        """
        output_path = output_path or GROUND_TRUTH_PATH
        output_path.parent.mkdir(parents=True, exist_ok=True)

        ground_truth = []
        chunks_to_process = chunks[: sample_size or len(chunks)]

        logger.info(f"Generating ground truth questions for {len(chunks_to_process)} chunks...")

        for i, chunk in enumerate(chunks_to_process):
            logger.info(
                f"Processing chunk {i + 1}/{len(chunks_to_process)}: {chunk.get('chunk_id')}"
            )

            result = self.generate_questions_for_chunk(
                chunk_id=chunk.get("chunk_id", f"chunk_{i}"),
                chunk_text=chunk.get("text", ""),
            )
            ground_truth.append(result)

        # Save to file
        with open(output_path, "w") as f:
            json.dump(ground_truth, f, indent=2)

        logger.info(f"Ground truth saved to {output_path}")
        return output_path

    def generate_from_chroma(
        self, output_path: Path | None = None, sample_size: int | None = None
    ) -> Path:
        """
        Generate ground truth directly from Chroma collection.

        Args:
            output_path: Where to save ground truth JSON
            sample_size: If set, only process first N chunks for testing

        Returns:
            Path to generated ground truth file
        """
        import chromadb

        chroma_path = BACKEND_DIR / "data" / "chroma_db"
        client = chromadb.PersistentClient(path=str(chroma_path))
        collection = client.get_or_create_collection(name="estate_documents")

        # Get all documents from collection
        all_docs = collection.get(include=["documents", "metadatas"])

        chunks = []
        for doc_id, text, metadata in zip(
            all_docs["ids"], all_docs["documents"], all_docs["metadatas"]
        ):
            if text:
                chunks.append({"chunk_id": doc_id, "text": text})

        return self.generate_ground_truth_from_collection(
            chunks, output_path=output_path, sample_size=sample_size
        )


def load_ground_truth(path: Path | None = None) -> list[dict[str, Any]]:
    """Load ground truth from JSON file."""
    path = path or GROUND_TRUTH_PATH
    if not path.exists():
        raise FileNotFoundError(f"Ground truth not found at {path}")

    with open(path) as f:
        return json.load(f)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)

    # Example: Generate ground truth from Chroma collection
    # Use sample_size for quick testing
    generator = GroundTruthGenerator(model="gpt-4o-mini")
    generator.generate_from_chroma(sample_size=5)
