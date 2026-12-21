# Enterprise RAG System

An end-to-end retrieval-augmented generation system for question
answering across heterogeneous enterprise data, with hybrid retrieval,
source citations, controlled retrieval experiments and a deployed
interactive application.

[Live Demo](https://huggingface.co/spaces/ashwini786/enterprise-rag-system) |
[Evaluation Results](results/final_evaluation.csv) |
[Architecture and Deployment](docs/deployment.md)

## Highlights

- Indexed 10,000 enterprise records across nine data sources,
  producing 46,705 chunks in the optimized index.
- Improved held-out Recall@5 from 62.12% to 83.12% through
  retrieval optimization.
- Reduced retrieval failure rate at 10 from 29.08% to 9.93%.
- Deployed grounded question answering with GPT-OSS-120B,
  source citations and interactive retrieval inspection.
- Versioned evaluation artifacts, reproducible configurations
  and automated testing through GitHub Actions.

## Retrieval Performance

Evaluated on 150 held-out questions after development-set optimization.

| Configuration | Recall@5 | MRR@5 | nDCG@10 | P95 retrieval latency |
| --- | ---: | ---: | ---: | ---: |
| Vanilla dense (BGE-small) | 62.12% | 0.5453 | 0.5563 | 523.20 ms |
| Standalone BM25 | 80.63% | 0.7534 | 0.7710 | 186.78 ms |
| Optimized hybrid | **83.12%** | **0.7566** | **0.7875** | 381.97 ms |

The optimized system achieved:

- +21.00 percentage points in Recall@5 over vanilla dense retrieval.
- +2.48 percentage points in Recall@5 over standalone BM25.
- 89.20% Recall@10 and 95.06% Recall@50.
Across the final development and held-out evaluation runs,
all 800 retrieval executions completed without technical errors.

Quality metrics use document-level rankings across the 141 held-out
questions with annotated evidence. Latency measures warm-model
retrieval from Kaggle to Qdrant Cloud, excluding answer generation.

## System Architecture

Optimized hybrid pipeline:

    EnterpriseRAG-Bench
            |
    Corpus selection and normalization
            |
    Token-aware chunking and metadata enrichment
            |
      +-----+-----+
      |           |
    BGE dense   BM25 sparse
      |           |
      +-----+-----+
            |
       Qdrant Cloud
            |
    User question and optional source filters
            |
      +-----+-----+
      |           |
    Dense       Sparse
    top 50      top 50
      |           |
      +-----+-----+
            |
    Weighted Reciprocal Rank Fusion
            |
    Document-aware context selection
            |
    GPT-OSS-120B via hosted inference
            |
    Response and citation validation
            |
    Gradio application

### Retrieval

- Fixed 384-token chunks with 48-token overlap.
- BGE-small-en-v1.5 dense embeddings and BM25 sparse representations.
- Title and source metadata enrichment in both retrieval branches.
- Weighted Reciprocal Rank Fusion with 25:75 dense-to-sparse weights.
- Configurable candidate depth and explicit multi-source filtering.

### Generation

- Up to 10 context chunks from distinct documents.
- Context-budget enforcement and exact-text deduplication.
- Evidence-grounded prompts with insufficient-evidence abstention.
- Structured response validation and citation identifier checking.
- Per-request latency, token usage and estimated inference cost.

## Interactive Application

The public application supports:

- Optimized hybrid and vanilla dense retrieval modes.
- Optional filtering across enterprise data sources.
- Generated answers with supporting source excerpts.
- Ranked retrieval results and selected generation context.
- Live latency, token usage and estimated list-price cost.
- Held-out benchmark results and architecture overview.

Hosted on Hugging Face Spaces using Gradio, Qdrant Cloud
and Qubrid inference.

[Open the application](https://huggingface.co/spaces/ashwini786/enterprise-rag-system)

## Dataset and Index

Built an evidence-aware corpus from
[Onyx EnterpriseRAG-Bench](https://huggingface.co/datasets/onyx-dot-app/EnterpriseRAG-Bench).

| Metric | Result |
| --- | ---: |
| Source corpus | 511,962 records |
| Selected corpus | 10,000 records |
| Enterprise data sources | 9 |
| Annotated evidence IDs included in corpus | 100% |
| Benchmark questions | 500 |
| Optimized index | 46,705 chunks |
| Embedding dimensions | 384 |

Sources include Slack, Gmail, Linear, Google Drive, HubSpot,
Fireflies, GitHub, Jira and Confluence.

Corpus preparation uses batched ingestion, conservative normalization,
deterministic record identities, BM25-based related-record mining
and seeded background sampling.

A stratified 70:30 development/test split separates annotated evidence
IDs between partitions. Dataset revisions, corpus manifests and
index configurations are versioned.

## Retrieval Optimization

### Development-set progression

| Configuration | Recall@5 | MRR@5 | nDCG@10 |
| --- | ---: | ---: | ---: |
| Vanilla dense | 56.20% | 0.4745 | 0.5004 |
| Standalone BM25 | 71.31% | 0.6448 | 0.6630 |
| Weighted hybrid | 73.74% | 0.6338 | 0.6634 |
| + Normalization | 73.47% | 0.6326 | 0.6645 |
| + Metadata enrichment | 75.73% | 0.6799 | 0.7031 |

Controlled experiments covered chunking, normalization, metadata
enrichment, fusion weights, cross-encoder reranking and context
selection.

The final configuration retains fixed chunking and weighted hybrid
retrieval without cross-encoder reranking.

### Ablation study

| Configuration | Dev Recall@5 | Dev MRR@5 | Dev nDCG@10 |
| --- | ---: | ---: | ---: |
| Selected hybrid | 75.73% | 0.6799 | 0.7031 |
| Without metadata | 73.47% | 0.6326 | 0.6645 |
| Without dense metadata | 75.84% | 0.6461 | 0.6789 |
| Without sparse metadata | 74.10% | 0.6589 | 0.6852 |
| Equal fusion weights | 71.38% | 0.6542 | 0.6815 |
| Without dense branch | 74.88% | 0.6794 | 0.6950 |
| Without sparse branch | 64.37% | 0.5427 | 0.5580 |

Configuration selection considers retrieval coverage and ranking
quality rather than a single metric.

[Retrieval progression](results/retrieval_summary.csv) |
[Ablation results](results/ablation.csv) |
[Experiment registry](results/experiment_registry.csv) |
[Held-out evaluation](results/final_evaluation.csv)

## Engineering

- Modular ingestion, indexing, retrieval, generation and evaluation.
- Deterministic identities and batched, idempotent indexing.
- Configurable retrieval and context-selection parameters.
- Bounded API retries, request timeouts and input validation.
- Server-side credentials and bounded public demo request capacity.
- Structured request metrics and failure handling.
- Dependency locking, automated tests and continuous integration.

## Technology Stack

| Layer | Technologies |
| --- | --- |
| Language | Python |
| Data processing | Hugging Face Datasets, Apache Arrow, SQLite FTS5, scikit-learn |
| Dense retrieval | BGE-small-en-v1.5, Sentence Transformers |
| Sparse retrieval | BM25, FastEmbed |
| Vector database | Qdrant Cloud |
| Generation | GPT-OSS-120B, OpenAI-compatible API, Qubrid |
| Application | Gradio |
| Deployment | Hugging Face Spaces, ZeroGPU |
| Experiment compute | Kaggle |
| Engineering | uv, Ruff, pytest, GitHub Actions |

## Reproducibility

Clone the repository and install the locked dependencies:

    git clone https://github.com/ashwinichaudhary97/enterprise-rag-system.git
    cd enterprise-rag-system
    uv sync --locked

Run the test suite:

    uv run --locked pytest -q

Run lint and formatting checks:

    uv run --locked ruff check .
    uv run --locked ruff format --check .

Install the application and embedding dependencies:

    uv sync --locked --extra app --extra embeddings

Local inference requires access to the configured Qdrant collections
and hosted LLM credentials.

Required environment variables:

- QDRANT_URL
- QDRANT_API_KEY
- QUBRID_API_KEY

Launch the application:

    uv run --locked python app.py

Corpus preparation, index construction and evaluation procedures
are documented in the repository. Raw corpus data and credentials
are not committed.

## Evaluation Scope and Limitations

- Retrieval evaluation uses a custom evidence-aware subset of
  synthetic enterprise data, not the official full-corpus benchmark.
- Related-record mining uses development questions only.
- Retrieval metrics measure annotated document evidence, not
  generated-answer correctness.
- Citation identifier validation does not establish factual support.
- Aggregate generation quality has not been benchmarked.
- Hosted latency includes infrastructure and GPU allocation overhead.
- The public demo is subject to request limits and provider filtering.

## Documentation

- [Architecture and deployment](docs/deployment.md)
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
- [Corpus manifest](data/manifests/corpus_10000_manifest.json)

## License

[MIT](LICENSE)
