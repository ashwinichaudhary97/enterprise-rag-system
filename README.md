<h1 align="center">Enterprise RAG System</h1>
<p align="center">Hybrid Retrieval · Evidence-Grounded Generation · Cloud Deployment</p>
<p align="center">
<img src="https://img.shields.io/badge/Python-3.11-blue" alt="Python">
<img src="https://img.shields.io/badge/Qdrant-Cloud-red" alt="Qdrant">
<img src="https://img.shields.io/badge/BGE-BM25-blue" alt="BGE and BM25">
<img src="https://img.shields.io/badge/GPT--OSS-120B-purple" alt="GPT-OSS">
<img src="https://img.shields.io/badge/Gradio-Hugging%20Face-orange" alt="Gradio">
<img src="https://img.shields.io/badge/Tests-245%20passed-green" alt="Tests">
<img src="https://img.shields.io/badge/License-MIT-green" alt="MIT">
</p>
<p align="center"><a href="https://ashwini786-enterprise-rag-system.hf.space">Live Demo</a> · <a href="https://github.com/ashwinichaudhary97/enterprise-rag-system">Source Code</a></p>

## 📌 Overview

End-to-end enterprise question answering using dense and sparse retrieval, weighted rank fusion, document-aware context selection and grounded generation with source citations.

| Records | Indexed chunks | Sources | Benchmark questions | Retrieval configurations | Passing tests |
|---:|---:|---:|---:|---:|---:|
| 10,000 | 46,705 | 9 | 500 | 39 | 245 |

## 📊 Key results

| Metric | Baseline | Selected / best measured |
|---|---:|---:|
| Recall@5 (deployed retrieval) | 62.12% | **83.12%** |
| Recall@5 (offline rank fusion) | 62.12% | **85.39%** |
| Answer correctness (context expansion) | 67.86% | **79.46%** |
| Faithfulness (matched applicable answers) | 96.02% | **98.82%** |
| Citation validity | 100% | 100% |

## 🔍 Final retrieval ablation

| Configuration | R@5 | R@10 | MRR@10 | NDCG@10 | Failure@10 | P50 |
|---|---:|---:|---:|---:|---:|---:|
| Dense Top 50 | 62.12 | 67.77 | 55.09 | 55.63 | 29.08 | 198 ms |
| BM25 Top 50 | 80.63 | 86.58 | 75.84 | 77.10 | 12.06 | 185 ms |
| Hybrid 25:75 Top 50 (deployed) | 83.12 | 89.20 | 76.19 | 78.75 | 9.93 | 378 ms |
| Hybrid 25:75 Top 100 | 83.83 | 89.68 | 75.24 | 78.10 | 9.22 | 492 ms |
| Hybrid + cross-encoder rank fusion (offline) | **85.39** | **90.92** | **80.14** | **81.68** | **7.09** | 29.99 s* |

Ranking scores are percentages on 141 evidence-bearing questions from the 150-question test partition. Offline rank fusion improves Recall@5 by 23.27 pp over dense retrieval. The deployed configuration retains lightweight hybrid retrieval.

*CPU reranking and context selection only; other latency values measure live retrieval in their respective benchmark runs.*

## 🧠 Final generation ablation

| Experiment | Correctness before | After | Matched questions | Decision |
|---|---:|---:|---:|---|
| Dense → hybrid | 46.15% | 63.46% | 26 | Selected |
| Completeness prompt | 66.67% | 69.17% | 60 | Selected |
| Context 10 → 15 chunks | 67.86% | **79.46%** | 56 | Selected |
| Cross-encoder augmentation | 79.63% | 82.41% | 54 | Rejected |
| High reasoning | 84.38% | 82.29% | 48 | Rejected |
| Question-aware selector + prompt | 80.77% | 78.85% | 52 | Rejected |
| Additional prompt revision | 52.27% | 45.45% | 22 | Rejected |
| Depth 100, document cap 1 | 97.37% | 89.47% | 19 | Rejected |

Each row is a paired comparison within its own cohort, not a sequential score progression. The selected configuration balances answer completeness, faithfulness and inference overhead.

### Context expansion results

| Metric | Before | After |
|---|---:|---:|
| Correctness | 67.86% | 79.46% |
| Reference fact coverage | 61.84% | 73.57% |
| Fully correct answers | 53.57% | 69.64% |
| Faithfulness | 96.02% | 98.82% |
| Citation support | 100% | 98.96% |
| Citation validity | 100% | 100% |
| Appropriate abstention | 94.64% | 98.21% |
| Mean context tokens | 3,699 | 5,551 |

56 matched questions; faithfulness and citation support use 48 applicable pairs.

### Extended generation evaluation

| Metric | Initial run | Extended run |
|---|---:|---:|
| Valid judgments | 56/65 | 99/150 |
| Correctness | 79.46% | 75.76% |
| Fact coverage | 73.57% | 72.62% |
| Fully correct | 69.64% | 64.65% |
| Faithfulness | 98.91% | 96.45% |
| Citation support | 99.04% | 97.66% |
| Citation validity | 100% | 100% |
| Appropriate abstention | 98.21% | 97.98% |

All 150 questions were attempted; quality scores are conditional on valid automated judgments. See [evaluation methodology and limitations](docs/evaluation_methodology.md) for benchmark scope, comparison protocols and evaluation independence.

## 🏗️ Architecture

```mermaid
flowchart TD
 A[EnterpriseRAG-Bench] --> B[Corpus selection and normalization]
 B --> C[384-token chunks / overlap 48]
 C --> D[Title and source metadata]
 D --> E[BGE dense vectors]
 D --> F[BM25 sparse vectors]
 E --> G[(Qdrant Cloud)]
 F --> G
 Q[User question] --> H[Dense Top 50]
 Q --> I[BM25 Top 50]
 G --> H
 G --> I
 H --> J[Weighted RRF 25:75]
 I --> J
 J --> K[Context: 15 chunks / cap 3]
 K --> L[GPT-OSS-120B]
 L --> M[Response and citation validation]
 M --> N[Gradio application]
```

Offline indexing is separate from online inference. The application and evaluation scripts share the same core package.

## 🛠️ Technology stack

| Component | Technology |
|---|---|
| Language and data | Python, Hugging Face Datasets, Apache Arrow, SQLite FTS5 |
| Dense / sparse embeddings | BGE-small-en-v1.5, FastEmbed BM25 |
| Vector database | Qdrant Cloud |
| Reranker (experimental) | ms-marco-MiniLM-L-6-v2 |
| Generator / judge | GPT-OSS-120B / DeepSeek V4.1 Flash |
| Inference | Qubrid, OpenAI-compatible API |
| UI and hosting | Gradio, Hugging Face Spaces |
| Experiment compute | Kaggle CPU and Tesla T4 |
| Tooling | uv, pytest, Ruff, GitHub Actions |

## 📂 Dataset and preparation

[EnterpriseRAG-Bench](https://huggingface.co/datasets/onyx-dot-app/EnterpriseRAG-Bench) contains 511,962 records across Slack, Gmail, Linear, Google Drive, Confluence, Jira, HubSpot, GitHub and Fireflies.

| Corpus selection | Records |
|---|---:|
| Mandatory evidence | 723 |
| BM25-related | 4,000 |
| Seeded background | 5,277 |
| Total | 10,000 |

All 722 annotated evidence IDs are included. Conflicting document versions are preserved using deterministic record identities. Related-record mining uses development questions only; gold answers are not indexed.

| Partition | Questions | Annotated evidence |
|---|---:|---:|
| Development | 350 | 329 |
| Test | 150 | 141 |

Grouped stratification with seed 42 separates annotated evidence IDs. This is a custom evidence-aware subset, not the official full-corpus leaderboard. Corpus preparation took 36.49 minutes on Kaggle CPU.

## 🧩 Chunking and indexing

Conservative normalization recovers serialized email lists while preserving raw content; 12.29% of selected records were affected. Source-aware alternatives recognize email headers, speaker boundaries, timestamps, headings and paragraphs.

| Strategy | Chunks | R@5 | R@10 | MRR@10 | NDCG@10 |
|---|---:|---:|---:|---:|---:|
| Raw fixed | 47,670 | 73.74 | 81.58 | 64.10 | 66.34 |
| Normalized fixed | 46,705 | 73.47 | 81.99 | 64.09 | 66.45 |
| Source-aware 75% | 49,206 | 71.72 | 81.92 | 63.70 | 66.26 |
| Source-aware 50% | 51,940 | 72.09 | 82.46 | 62.86 | 65.79 |

Development hybrid results, in percentages. Normalized fixed chunking retains competitive ranking with 10.08% fewer chunks than source-aware 50%.

| Index parameter | Value |
|---|---|
| Chunk size / overlap | 384 / 48 tokens |
| Dense dimensions / similarity | 384 / cosine |
| Model input limit | 512 tokens |
| Dense / sparse batch size | 64 / 256 |
| BM25 k1 / b | 1.2 / 0.75 |
| Metadata prefix limit | 64 tokens |
| Sparse IDF | Qdrant server-side |
| Payload indexes | Document ID, source type |

Deterministic point IDs and verified manifests enable repeatable batched upserts. Dataset and embedding model revisions are pinned.

## 🔬 Retrieval optimization

### Progressive development ablation

| Configuration | R@5 | R@10 | MRR@10 | NDCG@10 | Failure@10 |
|---|---:|---:|---:|---:|---:|
| Raw dense | 56.20 | 64.80 | 48.57 | 50.04 | 29.48 |
| Raw BM25 | 71.31 | 79.58 | 65.23 | 66.30 | 15.50 |
| Hybrid 25:75 | 73.74 | 81.58 | 64.10 | 66.34 | 13.68 |
| + Normalization | 73.47 | 81.99 | 64.09 | 66.45 | 13.07 |
| + Metadata | 75.73 | 83.76 | 68.76 | 70.31 | 11.25 |

### Metadata and fusion

| Metadata placement | R@5 | MRR@10 | NDCG@10 |
|---|---:|---:|---:|
| Neither | 73.47 | 64.09 | 66.45 |
| Dense only | 74.10 | 66.84 | 68.52 |
| BM25 only | 75.84 | 65.37 | 67.89 |
| Both | 75.73 | 68.76 | 70.31 |

| Dense:BM25 weight | R@5 | MRR@10 | NDCG@10 | Failure@10 |
|---|---:|---:|---:|---:|
| 100:0 | 64.37 | 54.70 | 55.80 | 25.53 |
| 0:100 | 74.88 | 68.53 | 69.50 | 13.98 |
| 50:50 | 71.38 | 66.56 | 68.15 | 12.77 |
| 25:75 | 75.73 | 68.76 | 70.31 | 11.25 |
| 10:90 | 76.03 | 68.11 | 69.69 | 12.77 |

Weighted RRF sums branch contributions `weight / (60 + rank)`; absent candidates contribute zero. Fusion operates on chunks, while ranking evaluation deduplicates original document IDs.

### Reranking and candidate depth

| Development configuration | R@5 | MRR@10 | NDCG@10 | Failure@10 |
|---|---:|---:|---:|---:|
| Hybrid | 75.73 | 68.76 | 70.31 | 11.25 |
| Direct rerank Top 20 | 75.76 | 69.60 | 70.37 | 11.55 |
| Direct rerank Top 50 | 74.59 | 69.42 | 69.59 | 11.85 |

Direct reranking offered limited gains. Weighted rank fusion was subsequently evaluated across 30 depth, weight and document-cap combinations, scoring 60,239 question-passage pairs. Best offline configuration: depth 100, hybrid:cross-encoder rank weights 75:25.

## 📑 Context selection

| Development configuration | Context recall | Complete evidence |
|---|---:|---:|
| Ranked 5 | 70.89% | 65.35% |
| Unique document 5 | 75.73% | 69.91% |
| Ranked 10 | 79.95% | 74.16% |
| Unique document 10 | 83.76% | 79.03% |
| Depth 50, cap 3, 15 chunks | 84.20% | 79.03% |
| Depth 50, cap 1, 15 chunks | 88.04% | 84.19% |
| Depth 100, cap 1, 15 chunks | 88.14% | 84.19% |
| Depth 100 + weighted reranking, cap 1 | 89.32% | 85.11% |

Greater document coverage did not guarantee better answers: depth 100/cap 1 reduced correctness from 97.37% to 89.47% on 19 matched development questions. Retained depth 50, cap 3, 15 chunks, exact-text deduplication and a 5,760-token content budget.

## 🤖 Generation and evaluation

The prompt treats retrieved documents as untrusted data, requires evidence citations and instructs abstention when evidence is insufficient. Structured validation checks answer fields, citation identifiers and abstention consistency.

The custom LLM-as-a-judge pipeline scores correctness (0, 0.5, 1), reference fact coverage, faithfulness, citation support and appropriate abstention. Citation validity checks identifiers, not factual entailment.

Cross-encoder augmentation was rejected due to reduced faithfulness and CPU overhead. High reasoning increased mean end-to-end latency from 4.67 to 8.57 seconds while reducing correctness. Answer refinement was stopped after 28 evaluations (73.21% correctness).

## ⚡ Performance and efficiency

| Retrieval configuration | P50 | P95 | P99 |
|---|---:|---:|---:|
| Dense | 198.01 ms | 523.20 ms | 1165.06 ms |
| BM25 | 184.58 ms | 186.78 ms | 187.84 ms |
| Hybrid | 377.50 ms | 381.97 ms | 389.40 ms |

Warm-model retrieval benchmarks include encoding and cloud search, not generation. Top-50 direct reranking on T4 took 445.20 ms P50; local CPU weighted reranking and selection took 29.99 s P50, with peak RSS 1,113.34 MiB. These are separate hardware and candidate-pool measurements.

Selected generation benchmark: 4.41 s P50 and 7.48 s P95 end-to-end latency.

## 🧪 Engineering and reliability

| Area | Implementation |
|---|---|
| Ingestion and indexing | Schema validation, deterministic IDs, batched processing, verified manifests |
| Generation | Structured JSON, evidence citations, abstention |
| Evaluation | Checkpointing, budget reservations, failure records |
| Security | Server-side secrets, read-only database access, restricted inference key |
| Runtime | Cached model initialization, bounded queue, request timeouts |
| Observability | Latency, token usage, estimated cost and failure categories |
| Quality | 245 passing tests, Ruff lint and formatting, GitHub Actions CI |
| Monitoring | Daily service-health workflow |

## 🚀 Deployment

[Live application](https://huggingface.co/spaces/ashwini786/enterprise-rag-system) provides dense and hybrid modes, optional source filtering, cited answers, evidence excerpts, ranked retrieval, selected context and live metrics.

Hugging Face Spaces uses Python 3.12.12, Gradio and CPU-first embedding inference. Qdrant Cloud and Qubrid provide external search and generation. Public requests are limited to 50 per process-local day, 1,000 characters per question and concurrency 1.

## 📁 Repository

| Path | Purpose |
|---|---|
| `src/enterprise_rag/` | Ingestion, indexing, retrieval, generation, evaluation |
| `app.py` | Interactive application |
| `configs/` | Versioned configuration |
| `scripts/`, `notebooks/` | Reproduction workflows |
| `data/manifests/` | Corpus and index provenance |
| `results/` | Experimental records |
| `tests/` | Regression tests |
| `docs/` | [Evaluation methodology](docs/evaluation_methodology.md), [failure log](docs/failure_log.md) |

## 💻 Local setup

Requires Python 3.11 and uv.

```bash
git clone https://github.com/ashwinichaudhary97/enterprise-rag-system.git
cd enterprise-rag-system
uv sync --locked --extra app --extra embeddings
```

Set `QDRANT_URL`, `QDRANT_API_KEY` and `QUBRID_API_KEY` in your environment. A compatible indexed Qdrant collection is required; raw corpus data and credentials are not committed.

```bash
uv run --locked --extra app --extra embeddings python app.py
uv run --locked pytest -q
uv run --locked ruff check .
uv run --locked ruff format --check .
```

Corpus preparation and indexing reproduction instructions are in the [evaluation methodology](docs/evaluation_methodology.md).

## License

[MIT](LICENSE)
