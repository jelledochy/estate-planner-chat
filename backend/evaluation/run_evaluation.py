"""Run complete RAG evaluation pipeline comparing models."""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Any

from evaluation.evaluate_relevance import RAGEvaluator, RelevanceScore
from evaluation.generate_ground_truth import GroundTruthGenerator, load_ground_truth

# Add backend to path
sys.path.insert(0, str(Path(__file__).parent))

from app.services.rag_service import RAGService

logger = logging.getLogger(__name__)


class RAGEvaluationPipeline:
    """Complete pipeline: generate truth → retrieve → evaluate → compare."""

    def __init__(self, output_dir: Path | None = None):
        self.output_dir = output_dir or Path(__file__).parent / "data" / "evaluation"
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def run_complete_evaluation(
        self,
        generate_ground_truth: bool = True,
        ground_truth_samples: int | None = None,
        judge_models: list[str] | None = None,
        retrieval_methods: list[str] | None = None,
        top_k: int = 5,
    ) -> dict[str, Any]:
        """
        Run complete evaluation pipeline.

        Args:
            generate_ground_truth: Generate new Q&A pairs or use existing
            ground_truth_samples: Number of chunks to generate questions from (for testing)
            judge_models: Models to use for judging ("gpt-4o", "gpt-4o-mini")
            retrieval_methods: Retrieval methods to evaluate ("semantic", "keyword", "hybrid")
            top_k: Number of results to retrieve per query
        """
        judge_models = judge_models or ["gpt-4o", "gpt-4o-mini"]
        retrieval_methods = retrieval_methods or ["semantic", "keyword", "hybrid"]

        logger.info("=" * 80)
        logger.info("RAG EVALUATION PIPELINE")
        logger.info("=" * 80)

        # Step 1: Generate ground truth
        logger.info("\n[STEP 1] Generating ground truth Q&A pairs...")
        if generate_ground_truth:
            ground_truth_path = self._generate_ground_truth(samples=ground_truth_samples)
        else:
            ground_truth_path = self.output_dir / "ground_truth.json"
            if not ground_truth_path.exists():
                logger.warning("Ground truth not found. Generating new one...")
                ground_truth_path = self._generate_ground_truth(samples=ground_truth_samples)

        ground_truth = load_ground_truth(ground_truth_path)
        logger.info(f"Loaded {len(ground_truth)} chunks with questions")

        # Step 2: Flatten Q&A pairs
        qa_pairs = []
        for chunk_data in ground_truth:
            if "error" in chunk_data:
                continue
            for qa in chunk_data.get("questions", []):
                qa_pairs.append(
                    {
                        "question": qa.get("question", ""),
                        "chunk_id": chunk_data.get("chunk_id", ""),
                        "expected_answer": qa.get("expected_answer_snippet", ""),
                    }
                )

        logger.info(f"Generated {len(qa_pairs)} Q&A pairs from ground truth")

        # Step 3: Initialize RAG service
        logger.info("\n[STEP 2] Initializing RAG service...")
        rag_service = RAGService()

        # Step 4: Run evaluations
        all_results = {}

        for retrieval_method in retrieval_methods:
            logger.info(f"\n--- Retrieval Method: {retrieval_method} ---")

            # Create retriever function
            if retrieval_method == "semantic":
                retriever = lambda q, tk=top_k: rag_service.search(q, top_k=tk, use_hybrid=False)
            elif retrieval_method == "keyword":
                # Keyword-only: Use BM25 results only and then rank
                retriever = lambda q, tk=top_k: rag_service._search_bm25(q, top_k=tk)
            else:  # hybrid
                retriever = lambda q, tk=top_k: rag_service.search(
                    q, top_k=tk, use_hybrid=True, alpha=0.5
                )

            retrieval_results = {"method": retrieval_method, "judges": {}}

            for judge_model in judge_models:
                logger.info(f"\n  Judge Model: {judge_model}")

                evaluator = RAGEvaluator(judge_model=judge_model)
                scores = evaluator.evaluate_batch(
                    qa_pairs,
                    retriever,
                    top_k=top_k,
                    retrieval_method=retrieval_method,
                )

                metrics = evaluator.compute_metrics(scores)
                retrieval_results["judges"][judge_model] = {
                    "metrics": metrics,
                    "num_evaluated": len(scores),
                }

                # Save detailed results
                results_path = evaluator.save_results(
                    scores, label=f"{retrieval_method}_{judge_model}"
                )

                logger.info(f"  Metrics:")
                for key, value in metrics.items():
                    if isinstance(value, float):
                        logger.info(f"    {key}: {value:.2f}")
                    else:
                        logger.info(f"    {key}: {value}")

            all_results[retrieval_method] = retrieval_results

        # Step 5: Save comparison report
        logger.info("\n[STEP 3] Generating comparison report...")
        report_path = self._save_comparison_report(all_results)

        # Step 6: Print summary
        self._print_comparison_summary(all_results)

        return {
            "ground_truth_path": str(ground_truth_path),
            "results_path": str(report_path),
            "qa_pairs_count": len(qa_pairs),
            "retrieval_methods": retrieval_methods,
            "judge_models": judge_models,
            "results": all_results,
        }

    def _generate_ground_truth(self, samples: int | None = None) -> Path:
        """Generate ground truth Q&A pairs."""
        logger.info("Generating synthetic questions using gpt-4o-mini...")
        generator = GroundTruthGenerator(model="gpt-4o-mini")
        return generator.generate_from_chroma(sample_size=samples or 20)

    def _save_comparison_report(self, results: dict[str, Any]) -> Path:
        """Save comparison report."""
        report_path = self.output_dir / "comparison_report.json"

        with open(report_path, "w") as f:
            json.dump(results, f, indent=2)

        logger.info(f"Comparison report saved to {report_path}")
        return report_path

    def _print_comparison_summary(self, results: dict[str, Any]) -> None:
        """Print formatted comparison summary."""
        logger.info("\n" + "=" * 80)
        logger.info("EVALUATION SUMMARY")
        logger.info("=" * 80)

        for method, method_results in results.items():
            logger.info(f"\n{method.upper()} Retrieval:")
            for judge_model, judge_results in method_results.get("judges", {}).items():
                metrics = judge_results.get("metrics", {})
                logger.info(f"\n  Judge: {judge_model}")
                logger.info(f"    Avg Relevance Score: {metrics.get('avg_relevance', 0):.1f}/100")
                logger.info(
                    f"    Answer Found Rate: {metrics.get('answer_found_rate', 0) * 100:.1f}%"
                )
                logger.info(
                    f"    High Quality (≥70): {metrics.get('high_quality_retrieval', 0) * 100:.1f}%"
                )

        logger.info("\n" + "=" * 80)


def main():
    parser = argparse.ArgumentParser(description="Evaluate RAG system")
    parser.add_argument(
        "--generate-truth",
        action="store_true",
        help="Generate new ground truth data",
    )
    parser.add_argument(
        "--samples",
        type=int,
        default=None,
        help="Number of chunks to sample for evaluation (for quick testing)",
    )
    parser.add_argument(
        "--judges",
        nargs="+",
        default=["gpt-4o", "gpt-4o-mini"],
        help="Judge models to use",
    )
    parser.add_argument(
        "--methods",
        nargs="+",
        default=["semantic", "keyword", "hybrid"],
        help="Retrieval methods to evaluate",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=5,
        help="Number of results to retrieve per query",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Output directory for results",
    )

    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    )

    pipeline = RAGEvaluationPipeline(output_dir=args.output_dir)
    results = pipeline.run_complete_evaluation(
        generate_ground_truth=args.generate_truth,
        ground_truth_samples=args.samples,
        judge_models=args.judges,
        retrieval_methods=args.methods,
        top_k=args.top_k,
    )

    logger.info("\nEvaluation complete!")
    logger.info(f"Results saved in: {Path(results['results_path']).parent}/")


if __name__ == "__main__":
    main()
