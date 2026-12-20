# Cross-Encoder Reranking

## Experimental Setup

The metadata-enriched weighted RRF configuration was evaluated
with cross-encoder reranking at candidate depths of 20 and 50.

- Model: `cross-encoder/ms-marco-MiniLM-L-6-v2`
- Maximum pair length: 512 tokens
- Inference batch size: 32
- Development questions: 350
- Evidence-eligible questions: 329
- Query-document pairs scored: 17,500

The reranker jointly scores the query and metadata-enriched
chunk text. Query and content are prioritized within the
token budget, with metadata reduced when necessary.

Both reranking depths reuse scores from the same top-50
candidate pool. Candidates outside the reranked prefix retain
their original relative order.

## Results

| Configuration | Recall@5 | Recall@10 | MRR@5 | nDCG@10 | Complete Evidence@10 |
|---|---:|---:|---:|---:|---:|
| Weighted RRF | 75.73% | 83.76% | 0.6799 | 0.7031 | 79.03% |
| RRF + rerank 20 | 75.76% | 83.64% | 0.6885 | 0.7037 | 79.03% |
| RRF + rerank 50 | 74.59% | 82.29% | 0.6859 | 0.6959 | 76.90% |

Top-20 reranking improved Recall@5 by 0.03 percentage points,
while top-50 reranking reduced it by 1.14 percentage points.

Top-20 reranking improved 22 questions and degraded 25.
Top-50 reranking improved 26 questions and degraded 32.

## Scoring Latency

Measured on a Kaggle T4 GPU with 50 candidates per query:

| Percentile | Scoring latency |
|---|---:|
| P50 | 445.20 ms |
| P95 | 483.98 ms |
| P99 | 491.12 ms |

These measurements include pair preparation and cross-encoder
inference, but exclude live retrieval. Top-20 scoring latency
was not independently measured.

## Decision

Retain metadata-enriched weighted RRF without reranking.
The tested cross-encoder did not provide sufficient evidence
coverage improvement to justify an additional inference stage.

The reusable reranker and complete experimental results
are retained for reproducibility.

## Artifacts

- Configuration: `configs/reranking.yaml`
- Implementation: `src/enterprise_rag/retrieval/reranking.py`
- Evaluation: `scripts/evaluate_reranking.py`
- Results and scores: `results/runs/reranking_10000/`
- Experiment registry: `results/experiment_registry.csv`

Results are development-set measurements on the custom
evidence-aware corpus.
