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

The preparation pipeline implements:

- Batched document ingestion and deterministic record identities.
- Conservative content normalization with raw content preservation.
- Evidence-aware selection using BM25 mining and seeded background sampling.
- Stratified 70:30 development/test split with disjoint annotated evidence IDs.
- Versioned manifests, integrity validation, and reproducible corpus construction.

## Technology Stack

Python, Hugging Face Datasets, Apache Arrow, SQLite FTS5,
scikit-learn, Kaggle, uv, Ruff, pytest, and GitHub Actions.

## Reproducibility

```bash
uv sync --locked
uv run --locked pytest -q
```

Dataset revisions, dependencies, benchmark splits, and corpus
selection configurations are versioned.

Evaluation uses a custom evidence-aware subset rather than the
official full-corpus benchmark. Related-record mining uses
development questions only.

## Documentation

- [Corpus analysis](docs/corpus_analysis.md)
- [Corpus preparation and reproduction](docs/corpus_preparation.md)
- [Failure log](docs/failure_log.md)
- [Corpus manifest](data/manifests/corpus_10000_manifest.json)

## Corpus indexing

The prepared corpus is indexed in Qdrant Cloud using BGE dense
embeddings and BM25 sparse vectors.

| Metric | Result |
|---|---:|
| Indexed chunks | 47,670 |
| Embedding dimensions | 384 |
| Indexing throughput | 59 chunks/sec |
| Total indexing pipeline time | 15.90 min |

- Token-aware chunking with deterministic chunk identities.
- Batched dense and sparse embedding generation.
- Named vectors with shared document payloads.
- Source and document metadata indexes.
- Verified corpus and index manifests.

See [Corpus indexing](docs/corpus_indexing.md) for configuration
and reproducibility details.
