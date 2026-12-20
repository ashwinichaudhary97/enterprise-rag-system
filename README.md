# Enterprise RAG System

A benchmark-driven retrieval-augmented generation project using
heterogeneous enterprise data from Onyx EnterpriseRAG-Bench.

## Retrieval Performance

Evaluated on 150 held-out questions after development-set optimization.

| Configuration | Recall@5 | MRR@5 | nDCG@10 | P95 latency |
| --- | ---: | ---: | ---: | ---: |
| Vanilla dense (BGE-small) | 62.12% | 0.5453 | 0.5563 | 523.20 ms |
| Standalone BM25 | 80.63% | 0.7534 | 0.7710 | 186.78 ms |
| Optimized hybrid | **83.12%** | **0.7566** | **0.7875** | 381.97 ms |

- Improved Recall@5 by 21.00 percentage points over vanilla dense retrieval.
- Achieved 95.06% Recall@50 and 89.20% Recall@10.
- Reduced retrieval failure rate at 10 from 29.08% to 9.93%.
- Completed 800 live retrieval executions across development and held-out runs without technical errors.

Quality metrics use document-level rankings across 141 held-out
questions with annotated evidence. Latency measures warm-model
retrieval from Kaggle to Qdrant Cloud.

## Retrieval Architecture

    Query
      |
      +-- BGE dense retrieval (top 50)
      |
      +-- BM25 sparse retrieval (top 50)
      |
      Weighted Reciprocal Rank Fusion (25:75)
      |
      Ranked chunks
      |
      Budget-aware context selection

- Token-aware fixed chunking with 384-token windows and 48-token overlap.
- Title and source metadata enrichment in both retrieval branches.
- Weighted rank fusion with configurable candidate depth.
- Explicit multi-source filtering.
- Document-aware context selection and exact-text deduplication.

## Dataset and Index

Built a reproducible, evidence-aware corpus from
[EnterpriseRAG-Bench](https://huggingface.co/datasets/onyx-dot-app/EnterpriseRAG-Bench).

| Metric | Result |
| --- | ---: |
| Source corpus | 511,962 records |
| Selected corpus | 10,000 records |
| Enterprise data sources | 9 |
| Annotated evidence coverage | 100% |
| Benchmark questions | 500 |
| Selected index | 46,705 chunks |
| Embedding dimensions | 384 |

- Batched ingestion, conservative normalization and deterministic identities.
- Evidence-aware selection using BM25 mining and seeded background sampling.
- Stratified 70:30 development/test split with disjoint annotated evidence IDs.
- Batched dense and sparse indexing in Qdrant Cloud.
- Versioned corpus, index and evaluation manifests.

## Retrieval Optimization

| Configuration | Dev Recall@5 | Dev MRR@5 | Dev nDCG@10 |
| --- | ---: | ---: | ---: |
| Vanilla dense | 56.20% | 0.4745 | 0.5004 |
| Standalone BM25 | 71.31% | 0.6448 | 0.6630 |
| Weighted hybrid | 73.74% | 0.6338 | 0.6634 |
| + Normalization | 73.47% | 0.6326 | 0.6645 |
| + Metadata enrichment | 75.73% | 0.6799 | 0.7031 |

Controlled experiments covered chunking, normalization, metadata
enrichment, fusion weights, cross-encoder reranking and context selection.

The selected configuration retains fixed chunking and weighted hybrid
retrieval without cross-encoder reranking.

[Full retrieval results](results/retrieval_summary.csv) |
[Ablation study](results/ablation.csv) |
[Held-out evaluation](results/final_evaluation.csv)

## Technology Stack

- Retrieval: BGE-small, Sentence Transformers, FastEmbed, BM25, Qdrant Cloud.
- Data processing: Hugging Face Datasets, Apache Arrow, SQLite FTS5, scikit-learn.
- Engineering: Python, uv, Ruff, pytest, GitHub Actions.
- Compute: Kaggle.

## Reproducibility

    uv sync --locked
    uv run --locked pytest -q

Dataset revisions, dependencies, benchmark splits, corpus and index
configurations, and evaluation manifests are versioned.

Evaluation uses a custom evidence-aware subset rather than the
official full-corpus benchmark. Related-record mining uses
development questions only.

## Documentation

- [Corpus analysis](docs/corpus_analysis.md)
- [Corpus preparation](docs/corpus_preparation.md)
- [Corpus indexing](docs/corpus_indexing.md)
- [Baseline retrieval](docs/baseline_retrieval.md)
- [Chunking experiments](docs/chunking_experiment.md)
- [Metadata experiments](docs/metadata_experiment.md)
- [Reranking experiments](docs/reranking_experiment.md)
- [Context selection](docs/context_selection.md)
- [Final retrieval evaluation](docs/final_retrieval.md)
- [Failure log](docs/failure_log.md)
- [Experiment registry](results/experiment_registry.csv)
- [Corpus manifest](data/manifests/corpus_10000_manifest.json)
