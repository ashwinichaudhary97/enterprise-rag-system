# Enterprise RAG System

An end-to-end retrieval-augmented generation system for enterprise
question answering, combining dense and sparse retrieval, grounded
answer generation, source citations and an interactive application.

[Live Demo](https://huggingface.co/spaces/ashwini786/enterprise-rag-system) |
[Evaluation Results](results/final_evaluation.csv) |
[Architecture](docs/deployment.md)

## Highlights

- Indexed 10,000 enterprise records across nine data sources,
  producing 46,705 chunks in the optimized index.
- Improved held-out Recall@5 from 62.12% to 83.12%
  (+21.00 percentage points).
- Reduced retrieval failure rate at 10 from 29.08% to 9.93%.
- Deployed GPT-OSS-120B question answering with source citations,
  retrieval inspection and live request metrics.
- Reproducible experiments, locked dependencies and automated CI.

## Retrieval Performance

Evaluated on 150 held-out questions after development-set optimization.

| Configuration | Recall@5 | MRR@5 | nDCG@10 | P95 retrieval latency |
| --- | ---: | ---: | ---: | ---: |
| Vanilla dense (BGE-small) | 62.12% | 0.5453 | 0.5563 | 523.20 ms |
| Standalone BM25 | 80.63% | 0.7534 | 0.7710 | 186.78 ms |
| Optimized hybrid | **83.12%** | **0.7566** | **0.7875** | 381.97 ms |

The optimized configuration also achieved 89.20% Recall@10
and improved Recall@5 by 2.48 percentage points over standalone BM25.

All 800 retrieval executions across the final development and
held-out runs completed without technical errors.

Quality metrics use document-level rankings across the 141 held-out
questions with annotated evidence. Latency measures warm-model
retrieval from Kaggle to Qdrant Cloud, excluding answer generation.

## Generation Performance

Evaluated GPT-OSS-120B on 45 randomly sampled held-out questions
using DeepSeek V4.1 Flash as an automated judge.

| Metric | Dense baseline | Optimized hybrid |
| --- | ---: | ---: |
| Mean correctness | 46.15% | **63.46%** |
| Reference fact coverage | 46.79% | **60.26%** |
| Fully correct answers | 30.77% | **53.85%** |
| Faithfulness | 97.73% | **98.89%** |

Quality comparisons use 26 successfully evaluated question pairs;
faithfulness uses 15 jointly applicable pairs.

Of 90 planned evaluations, 65 completed successfully
(35 baseline, 30 optimized). Provider filtering and judge
truncation limited evaluation coverage.

### Generation Optimization

A completeness-oriented prompt and expanded evidence context
improved answer quality without task-specific model fine-tuning.

| Metric | Previous context | Expanded context |
| --- | ---: | ---: |
| Mean correctness | 67.86% | **79.46%** |
| Reference fact coverage | 61.84% | **73.57%** |
| Faithfulness | 96.02% | **98.82%** |
| Appropriate abstention | 94.64% | **98.21%** |

The comparison uses 56 matched questions, with 48 jointly
applicable pairs for faithfulness. Expanded context completed
56 of 65 attempted evaluations.

Across all 56 completed Expanded 15 evaluations, faithfulness
was 98.91%, citation support was 99.04%, and citation validity
was 100%.

In a separate 48-question matched reasoning comparison,
the selected configuration achieved 84.38% correctness,
compared with 82.29% for high reasoning.

These are development optimization results on reused benchmark
questions, not independent held-out estimates of the final system.

[Generation evaluation methodology and results](docs/generation_evaluation.md)

## System Architecture

Offline indexing:

    EnterpriseRAG-Bench
            |
    Corpus selection and normalization
            |
    Token-aware chunking and metadata enrichment
            |
      BGE dense + BM25 sparse
            |
        Qdrant Cloud

Online inference (optimized mode):

    User question + optional source filters
            |
      Dense top 50 + Sparse top 50
            |
      Weighted Reciprocal Rank Fusion
            |
      Document-aware context selection
            |
      GPT-OSS-120B
            |
      Response and citation validation
            |
      Gradio application

### Implementation

- Fixed 384-token chunks with 48-token overlap.
- BGE-small-en-v1.5 dense embeddings (384 dimensions)
  and BM25 sparse representations.
- Title and source metadata enrichment in both retrieval branches.
- Weighted Reciprocal Rank Fusion (25:75 dense-to-sparse).
- Up to 15 context chunks, with a maximum of three per document,
  exact-text deduplication and a 5,760-token content budget.
- Evidence-grounded prompts, insufficient-evidence abstention
  and structured response validation.
- Deterministic record identities, batched idempotent indexing,
  bounded API retries and request timeouts.

## Interactive Application

The public demo provides baseline dense and optimized hybrid modes,
multi-source filtering, cited answers, supporting evidence excerpts,
ranked retrieval results and selected generation context.

It also displays retrieval and generation latency, token usage,
estimated inference cost and retrieval and generation benchmark results.

Hosted on Hugging Face Spaces using Gradio, Qdrant Cloud
and Qubrid inference, with server-side credentials and request limits.

## Dataset

Built an evidence-aware subset of
[Onyx EnterpriseRAG-Bench](https://huggingface.co/datasets/onyx-dot-app/EnterpriseRAG-Bench).

| Metric | Result |
| --- | ---: |
| Source corpus | 511,962 records |
| Selected corpus | 10,000 records |
| Enterprise data sources | 9 |
| Benchmark questions | 500 |
| Annotated evidence IDs included in corpus | 100% |
| Optimized index | 46,705 chunks |

Sources: Slack, Gmail, Linear, Google Drive, HubSpot,
Fireflies, GitHub, Jira and Confluence.

Corpus construction combines annotated evidence, BM25-based
related-record mining using development questions and seeded
background sampling. A stratified 70:30 development/test split
separates annotated evidence IDs between partitions.

## Retrieval Optimization

| Development configuration | Recall@5 | MRR@5 | nDCG@10 |
| --- | ---: | ---: | ---: |
| Vanilla dense | 56.20% | 0.4745 | 0.5004 |
| Standalone BM25 | 71.31% | 0.6448 | 0.6630 |
| Weighted hybrid | 73.74% | 0.6338 | 0.6634 |
| + Normalization | 73.47% | 0.6326 | 0.6645 |
| + Metadata enrichment | 75.73% | 0.6799 | 0.7031 |

Controlled experiments covered chunking, normalization, metadata,
fusion weights, cross-encoder reranking and context selection.

The selected configuration retains fixed chunking and weighted hybrid
retrieval without cross-encoder reranking, balancing evidence coverage,
ranking quality and retrieval cost.

[Development results](results/retrieval_summary.csv) |
[Ablation study](results/ablation.csv) |
[Experiment registry](results/experiment_registry.csv) |
[Evaluation methodology](docs/final_retrieval.md)

## Technology Stack

Python, Hugging Face Datasets, Apache Arrow, SQLite FTS5,
scikit-learn, Sentence Transformers, BGE, FastEmbed, BM25,
Qdrant Cloud, GPT-OSS-120B, OpenAI-compatible API, Qubrid,
Gradio, Hugging Face Spaces (CPU-first inference), Kaggle,
uv, Ruff, pytest and GitHub Actions.

## Repository Structure

| Path | Purpose |
| --- | --- |
| `app.py` | Interactive application |
| `src/enterprise_rag/` | Ingestion, indexing, retrieval, generation and evaluation |
| `configs/` | Versioned system and experiment configurations |
| `scripts/` | Corpus preparation, indexing and evaluation |
| `notebooks/` | Reproduction workflows |
| `data/manifests/` | Corpus, split and index provenance |
| `results/` | Benchmark summaries and detailed experiment records |
| `docs/` | Technical documentation |
| `tests/` | Automated regression tests |

## Local Setup

Requires Python 3.11 and uv.

    git clone https://github.com/ashwinichaudhary97/enterprise-rag-system.git
    cd enterprise-rag-system
    uv sync --locked

Run automated checks:

    uv run --locked pytest -q
    uv run --locked ruff check .
    uv run --locked ruff format --check .

Local inference requires access to the configured Qdrant collections
and the following environment variables:

- `QDRANT_URL`
- `QDRANT_API_KEY`
- `QUBRID_API_KEY`

Install application dependencies and launch:

    uv sync --locked --extra app --extra embeddings
    uv run --locked --extra app --extra embeddings python app.py

Raw corpus data and credentials are not committed.
Corpus preparation, indexing and evaluation procedures are
documented below.

## Evaluation Scope and Limitations

- Results use a custom evidence-aware subset of synthetic enterprise
  data, not the official full-corpus benchmark.
- Retrieval metrics measure annotated document evidence, not
  generated-answer correctness.
- Citation identifier validation does not establish factual support.
- Generation scores use automated LLM judgments on successfully
  evaluated pairs; execution failures may introduce selection bias.
- Final generation optimization reused previously evaluated questions.
  No independent evaluation of the final generation configuration is available.
- Hosted latency includes infrastructure and external service overhead.
- The public demo is subject to request limits and provider filtering.

## Technical Documentation

- [Architecture and deployment](docs/deployment.md)
- Data: [Analysis](docs/corpus_analysis.md),
  [Preparation](docs/corpus_preparation.md),
  [Indexing](docs/corpus_indexing.md)
- Retrieval: [Baseline](docs/baseline_retrieval.md),
  [Chunking](docs/chunking_experiment.md),
  [Metadata](docs/metadata_experiment.md),
  [Reranking](docs/reranking_experiment.md)
- Evaluation: [Context selection](docs/context_selection.md),
  [Final retrieval](docs/final_retrieval.md),
  [Generation evaluation](docs/generation_evaluation.md),
  [Failure log](docs/failure_log.md)
- [Corpus manifest](data/manifests/corpus_10000_manifest.json)




## Additional retrieval and context experiments

Further offline experiments compared retrieval depth, cross-encoder
rank fusion and document-diverse context selection.

| Metric | Production | Weighted reranker | Lightweight candidate |
|---|---:|---:|---:|
| Recall@10 | 89.20% | 90.92% | 89.68% |
| MRR@10 | 76.19% | 80.14% | 75.24% |
| NDCG@10 | 78.75% | 81.68% | 78.10% |
| Context recall | 91.47% | 91.71% | 92.48% |
| Complete context evidence | 88.65% | 90.07% | 90.07% |

The cross-encoder improved retrieval ranking but introduced
31.45 seconds of mean local CPU reranking and selection overhead.
The lightweight configuration improved document-level context
coverage without additional model inference.

These are offline experimental results on the reused benchmark
partition, not deployed generation performance.

See the [experiment report](docs/retrieval_depth_optimization.md)
for methodology, complete comparisons and limitations.

## License

[MIT](LICENSE)
