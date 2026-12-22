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
- Improved offline Recall@5 from 62.12% to 85.39%
  through hybrid retrieval and cross-encoder rank fusion.
- Reduced offline retrieval failure rate at 10 from 29.08% to 7.09%.
- Achieved 83.12% Recall@5 with the deployed lightweight hybrid
  configuration.
- Deployed GPT-OSS-120B question answering with source citations,
  retrieval inspection and live request metrics.
- Reproducible experiments, locked dependencies and automated CI.

## Retrieval Performance

| Metric | Dense baseline | Deployed hybrid | Offline reranking |
| --- | ---: | ---: | ---: |
| Recall@5 | 62.12% | 83.12% | **85.39%** |
| Recall@10 | 67.77% | 89.20% | **90.92%** |
| Recall@50 | 80.82% | 95.06% | **96.03%** |
| MRR@5 | 54.53% | 75.66% | **79.69%** |
| MRR@10 | 55.09% | 76.19% | **80.14%** |
| NDCG@10 | 55.63% | 78.75% | **81.68%** |
| Precision@5 | 17.73% | 23.55% | **24.11%** |
| Hit Rate@10 | 70.92% | 90.07% | **92.91%** |
| Complete Retrieval@10 | 63.83% | 86.52% | **87.94%** |
| Failure Rate@10 | 29.08% | 9.93% | **7.09%** |

Document-level evaluation on 141 questions with annotated evidence from the 150-question test partition.

**Benchmark note:** The best offline retrieval configuration uses cross-encoder rank fusion. The deployed application retains lightweight hybrid retrieval. Offline optimization results use a previously evaluated benchmark partition.

[Retrieval methodology](docs/final_retrieval.md) | [Optimization results](docs/retrieval_depth_optimization.md)

## Generation Performance

GPT-OSS-120B with evidence-grounded prompting and expanded context,
evaluated using DeepSeek V4.1 Flash.

| Metric | Score |
| --- | ---: |
| Answer Correctness | **79.46%** |
| Faithfulness | **98.91%** |
| Citation Support | **99.04%** |
| Citation Validity | **100%** |
| Appropriate Abstention | **98.21%** |

Reported optimization results cover 56 successfully judged questions
out of 65 attempted, using previously evaluated benchmark questions.
Metrics with conditional applicability use their respective denominators.

[Complete generation evaluation and methodology](docs/generation_evaluation.md)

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

## Evaluation

Results use a custom evidence-aware subset of EnterpriseRAG-Bench.
Retrieval and generation are evaluated separately.

See the linked evaluation reports for complete metrics, benchmark
scope, execution coverage, experimental comparisons and limitations.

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
- [Retrieval depth optimization](docs/retrieval_depth_optimization.md)
- [Final configuration validation](docs/final_configuration_validation.md)
- [Corpus manifest](data/manifests/corpus_10000_manifest.json)




## License

[MIT](LICENSE)
