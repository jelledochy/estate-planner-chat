# RAG Evaluation Framework

Complete evaluation pipeline for your RAG system with ground truth generation and LLM-as-judge assessment.

## Overview

This framework evaluates your RAG system across three dimensions:

1. **Ground Truth Generation** - Synthetically generate 5 Q&A pairs per document chunk
2. **Retrieval Evaluation** - Test different retrieval methods (semantic, BM25, hybrid)
3. **LLM-as-Judge Scoring** - Use GPT-4o or GPT-4o-mini to evaluate relevance

## Architecture

```
generate_ground_truth.py
  ├─ Generate 5 questions per chunk using GPT-4o-mini
  ├─ Creates JSON with questions & expected answer snippets
  └─ Outputs: backend/data/evaluation/ground_truth.json

evaluate_relevance.py
  ├─ Initialize RAG service
  ├─ Retrieve documents for each generated question
  ├─ Use judge model to score relevance (0-100)
  ├─ Compute metrics: avg relevance, answer found rate, etc.
  └─ Output: JSON with detailed scores per question

run_evaluation.py
  ├─ Orchestrate full pipeline
  ├─ Compare multiple retrieval methods
  ├─ Compare multiple judge models
  ├─ Generate comparison reports
  └─ Output: comparison_report.json with metrics
```

## Quick Start

### 1. Generate Ground Truth (Quick Test)

```bash
cd /workspace/backend

# Generate questions for 5 sample chunks only
python -m evaluation.generate_ground_truth
```

This will:
- Query your Chroma collection
- Generate 5 questions per chunk using GPT-4o-mini
- Save to `data/evaluation/ground_truth.json`

### 2. Run Full Evaluation

```bash
# Compare semantic vs keyword vs hybrid retrieval
# Judge using both GPT-4o and GPT-4o-mini
python evaluation/run_evaluation.py \
  --generate-truth \
  --samples 10 \
  --judges gpt-4o gpt-4o-mini \
  --methods semantic keyword hybrid \
  --top-k 5
```

### 3. View Results

Results are saved in `backend/data/evaluation/`:

```
comparison_report.json          # High-level comparison
eval_results_gpt-4o_*.json      # Detailed scores (GPT-4o judge)
eval_results_gpt-4o-mini_*.json # Detailed scores (GPT-4o-mini judge)
ground_truth.json               # Generated Q&A pairs
```

## Understanding the Metrics

After evaluation, you'll see metrics like:

```
Avg Relevance Score: 82.3/100
  ↓
  Measure of how relevant retrieved docs are to the question
  90-100: Perfect match
  70-89: Good, mostly relevant
  50-69: Partial match
  0-49: Poor/irrelevant

Answer Found Rate: 92.5%
  ↓
  Percentage of questions where judge found an answer in retrieved docs

High Quality (≥70): 78.2%
  ↓
  Percentage of retrievals ranked "good" or better
```

## Comparison Strategy

### To choose between GPT-4o and GPT-4o-mini:

Run with both as judges:

```bash
python evaluation/run_evaluation.py \
  --judges gpt-4o gpt-4o-mini \
  --samples 20
```

Compare in `comparison_report.json`:
- **Relevance scores**: Do they differ significantly?
- **Answer found rate**: Any meaningful difference?
- **Cost**: GPT-4o-mini is ~5x cheaper but may judge differently

**Recommendation**: 
- If scores are similar → use GPT-4o-mini for cost savings
- If GPT-4o consistently higher scores → use GPT-4o for higher standards

### To choose between retrieval methods:

Run all three methods:

```bash
python evaluation/run_evaluation.py \
  --methods semantic keyword hybrid \
  --judges gpt-4o-mini  # cheaper for testing
```

Compare in `comparison_report.json`:
- **Semantic only**: Good for semantic understanding but misses keywords
- **Keyword (BM25)**: Best for exact term matching
- **Hybrid**: Best of both (highest answer found rate)

## Detailed Usage

### Generate Questions Only

```bash
python -c "
from evaluation.generate_ground_truth import GroundTruthGenerator

generator = GroundTruthGenerator(model='gpt-4o-mini')
path = generator.generate_from_chroma(sample_size=50)
print(f'Saved to {path}')
"
```

### Evaluate with Custom Settings

```bash
python -c "
from evaluation.evaluate_relevance import RAGEvaluator
from app.services.rag_service import RAGService
from evaluation.generate_ground_truth import load_ground_truth

rag = RAGService()
ground_truth = load_ground_truth()

# Get first 5 Q&A pairs
qa_pairs = []
for chunk in ground_truth[:5]:
    for q in chunk['questions']:
        qa_pairs.append({
            'question': q['question'],
            'chunk_id': chunk['chunk_id']
        })

evaluator = RAGEvaluator(judge_model='gpt-4o-mini')
scores = evaluator.evaluate_batch(
    qa_pairs,
    rag.search,
    top_k=5,
    retrieval_method='hybrid'
)

metrics = evaluator.compute_metrics(scores)
print(f'Average Relevance: {metrics[\"avg_relevance\"]:.1f}')
print(f'Answer Found: {metrics[\"answer_found_rate\"] * 100:.1f}%')
"
```

## Output Structure

### ground_truth.json

```json
[
  {
    "chunk_id": "purchase_001-p1-c1",
    "chunk_text": "...",
    "questions": [
      {
        "question": "Who were the parties involved in this transaction?",
        "expected_answer_snippet": "John Smith and Jane Doe"
      },
      ...
    ],
    "model": "gpt-4o-mini",
    "usage": { "prompt_tokens": 450, ... }
  },
  ...
]
```

### eval_results_gpt4o_hybrid_*.json

```json
{
  "judge_model": "gpt-4o",
  "num_samples": 25,
  "average_relevance": 82.3,
  "found_answer_rate": 0.92,
  "scores": [
    {
      "question": "Who were the parties?",
      "chunk_id": "purchase_001-p1-c1",
      "top_k": 5,
      "retrieved_doc_ids": ["purchase_001-p1-c1", "purchase_002-p1-c1", ...],
      "overall_relevance": 95,
      "found_answer": true,
      "document_scores": [
        {
          "doc_id": "purchase_001-p1-c1",
          "relevance": 95,
          "reasoning": "Directly contains the answer..."
        }
      ],
      "model_used": "gpt-4o",
      "retrieval_method": "hybrid",
      "usage": { ... }
    },
    ...
  ]
}
```

### comparison_report.json

```json
{
  "semantic": {
    "method": "semantic",
    "judges": {
      "gpt-4o": {
        "metrics": {
          "avg_relevance": 78.5,
          "answer_found_rate": 0.88,
          ...
        }
      },
      "gpt-4o-mini": {
        "metrics": { ... }
      }
    }
  },
  "keyword": { ... },
  "hybrid": { ... }
}
```

## Cost Estimation

For 100 document chunks (500 questions total), rough costs:

**Ground Truth Generation** (gpt-4o-mini):
- ~50k tokens @ $0.15/1M = ~$7.50

**Evaluation** (5 retrieval calls + 1 judge call per question):
- With gpt-4o: ~$100-150
- With gpt-4o-mini: ~$20-30

**Total**: $27-180 depending on model choice

## Troubleshooting

**Q: "JSONDecodeError" when generating questions**
- A: LLM didn't return valid JSON. Try:
  ```bash
  python evaluation/run_evaluation.py --generate-truth --samples 3
  ```
  (Start small to debug)

**Q: Low relevance scores**
- A: Check if your RAG retrieval is working. Run:
  ```bash
  python -c "
  from app.services.rag_service import RAGService
  rag = RAGService()
  results = rag.search('Who purchased the property?', top_k=5)
  print(f'{len(results)} results retrieved')
  "
  ```

**Q: Which judge model should I use?**
- A: Start with `gpt-4o-mini` for cost. Only use `gpt-4o` if you need higher accuracy for comparison.

## Next Steps

1. Run evaluation on your full dataset
2. Identify which retrieval method scores highest
3. Compare judge model scores - use cheaper model if aligned
4. Monitor metrics as you improve RAG (e.g., chunking strategy)
5. Set baseline metrics to track improvements over time
