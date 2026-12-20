# Enterprise RAG System

A benchmark-driven retrieval-augmented generation project using
heterogeneous enterprise data from Onyx EnterpriseRAG-Bench.

## Dataset and Corpus Preparation

Built a reproducible, evidence-aware corpus from
[EnterpriseRAG-Bench](https://huggingface.co/datasets/onyx-dot-app/EnterpriseRAG-Bench).

| Metric | Result |
| --- | ---: |
| Source corpus | 511,962 records |
| Selected corpus | 10,000 records |
| Enterprise data sources | 9 |
| Annotated evidence coverage | 100% |
| Benchmark questions | 500 |

- Batched ingestion and deterministic record identities.
- Conservative content normalization with raw content preservation.
- Evidence-aware selection using BM25 mining and seeded background sampling.
- Stratified 70:30 development/test split with disjoint annotated evidence IDs.
- Versioned manifests and reproducible corpus construction.

## Corpus Indexing

The prepared corpus is indexed in Qdrant Cloud using BGE dense
embeddings and BM25 sparse vectors.

| Metric | Result |
| --- | ---: |
| Indexed chunks | 47,670 |
| Embedding dimensions | 384 |
| Indexing throughput | 59 chunks/sec |
| Total indexing pipeline time | 15.90 min |

- Token-aware chunking with deterministic chunk identities.
- Batched dense and sparse embedding generation.
- Named vectors with shared document payloads.
- Source and document metadata indexes.
- Verified corpus and index manifests.

## Retrieval Evaluation

Evaluated dense and BM25 retrieval on 350 development questions,
completing 700 retrieval executions without technical errors.

| Configuration | Recall@5 | MRR@5 | nDCG@10 | P95 latency |
| --- | ---: | ---: | ---: | ---: |
| BM25 | 71.31% | 0.6448 | 0.6630 | 187.63 ms |
| Dense (BGE-small) | 56.20% | 0.4745 | 0.5004 | 200.80 ms |

The combined candidate pool achieved 93.35% annotated evidence recall.

Metrics use document-level rankings across 329 questions with
annotated evidence. Latency measures warm-model retrieval from
Kaggle to Qdrant Cloud.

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
- [Baseline retrieval evaluation](docs/baseline_retrieval.md)
- [Failure log](docs/failure_log.md)
- [Corpus manifest](data/manifests/corpus_10000_manifest.json)
