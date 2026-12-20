# Baseline Retrieval Evaluation

## Configuration

| Parameter | Value |
| --- | --- |
| Corpus records | 10,000 |
| Indexed chunks | 47,670 |
| Chunking | Fixed token windows, 384 tokens, 48-token overlap |
| Indexed content | Raw content |
| Dense model | BAAI/bge-small-en-v1.5 |
| Sparse model | Qdrant/bm25 |
| Candidate depth | 50 chunks per branch |
| Source filtering | Disabled |
| Evaluation split | Development |
| Development questions | 350 |
| Evidence-bearing questions | 329 |
| Questions without annotated evidence | 21 |
| Compute | Kaggle, Tesla T4 |
| Vector database | Qdrant Cloud |

Retrieval metrics use unique original document IDs. Questions without
annotated evidence are excluded from evidence-based metrics but included
in latency measurements. The 150 held-out questions were not evaluated.

## Results

| Metric | Dense | BM25 |
| --- | ---: | ---: |
| Recall@5 | 0.5620 | 0.7131 |
| Recall@10 | 0.6480 | 0.7958 |
| Recall@50 | 0.7662 | 0.9122 |
| MRR@5 | 0.4745 | 0.6448 |
| nDCG@10 | 0.5004 | 0.6630 |
| Complete Evidence Rate@10 | 0.6109 | 0.7447 |
| Retrieval Failure Rate@10 | 0.2948 | 0.1550 |
| P95 latency (ms) | 200.80 | 187.63 |

All 700 retrieval executions completed without technical errors.
The benchmark loop completed in 135.22 seconds.

Latency includes query encoding and cloud retrieval, excluding model
initialization and LLM generation.

## Error Analysis

BM25 exceeded dense Recall@5 by 15.12 percentage points.

| Question type | Questions | Dense Recall@5 | BM25 Recall@5 |
| --- | ---: | ---: | ---: |
| Basic | 123 | 0.6341 | 0.8211 |
| Completeness | 14 | 0.2788 | 0.3961 |
| Conflicting information | 14 | 0.7143 | 0.8571 |
| Constrained | 21 | 0.9048 | 0.8333 |
| Intra-document reasoning | 28 | 0.8571 | 1.0000 |
| Miscellaneous | 14 | 0.9286 | 1.0000 |
| Project-related | 28 | 0.4281 | 0.4491 |
| Semantic | 87 | 0.2874 | 0.5057 |

Semantic, project-related and completeness questions showed the
lowest top-five evidence recall.

### Candidate Complementarity

| Evidence discovery | Questions |
| --- | ---: |
| Both branches | 261 |
| Dense only | 5 |
| BM25 only | 47 |
| Neither branch | 16 |

The combined candidate pool achieved 93.35% evidence recall and
89.97% complete evidence coverage. These are candidate-pool
measurements, not achieved hybrid ranking scores.

BM25 retrieved evidence outside the top five for 49 questions
that had no evidence in their top-five results.

Mean unique documents per candidate list were 39.09 for dense
retrieval and 34.23 for BM25.

The findings establish ranking and candidate coverage limitations.
The cause of dense retrieval underperformance remains unconfirmed.

## Reproducibility

- Benchmark implementation: commit `95c9f7c`.
- [Evaluation notebook](../notebooks/04_baseline_retrieval.ipynb)
- [Index manifest](../data/manifests/index_10000_manifest.json)
- [Run manifest](../results/runs/baseline_10000/run_manifest.json)
- [Aggregate results](../results/runs/baseline_10000/retrieval_summary.csv)
- [Per-question results](../results/runs/baseline_10000/per_question.csv)

The benchmark uses a custom evidence-aware corpus rather than the
official full-corpus evaluation. Development-question BM25 mining
influences corpus composition.

Candidate rankings were cached with document and chunk identities,
ranks, and scores. The cache is retained separately from the repository,
with its SHA256 recorded in the run manifest.
