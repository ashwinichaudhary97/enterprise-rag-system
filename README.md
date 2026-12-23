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

| Metric | Baseline | Selected / best measured | Change |
|---|---:|---:|---:|
| Retrieval Recall@5 (offline rank fusion) | 62.12% | **85.39%** | +23.27 pp |
| Retrieval failure@10 (offline rank fusion) | 29.08% | **7.09%** | −21.99 pp |
| Correctness (matched context expansion) | 67.86% | **79.46%** | +11.61 pp |
| Faithfulness (matched applicable answers) | 96.02% | **98.82%** | +2.80 pp |

## 🔍 Final retrieval ablation

| Configuration | R@5 | R@10 | MRR@10 | NDCG@10 | Failure@10 | P50 |
|---|---:|---:|---:|---:|---:|---:|
| Dense Top 50 | 62.12 | 67.77 | 55.09 | 55.63 | 29.08 | 198 ms |
| BM25 Top 50 | 80.63 | 86.58 | 75.84 | 77.10 | 12.06 | 185 ms |
| Hybrid 25:75 Top 50 (deployed) | 83.12 | 89.20 | 76.19 | 78.75 | 9.93 | 378 ms |
| Hybrid 25:75 Top 100 | 83.83 | 89.68 | 75.24 | 78.10 | 9.22 | 492 ms |
| Depth 100 + cross-encoder RRF (75:25; offline) | **85.39** | **90.92** | **80.14** | **81.68** | **7.09** | 29.99 s* |

Ranking scores are percentages on 141 evidence-bearing questions from the 150-question test partition. Offline rank fusion improves Recall@5 by 23.27 pp over dense retrieval. The deployed configuration retains lightweight hybrid retrieval.

*CPU reranking and context selection only; other latency values measure live retrieval in their respective benchmark runs.*

## 🧠 Generation ablation

| Configuration | Judged | Correctness | Faithfulness | Citation support | Citation validity | Appropriate abstention | P50 E2E |
|---|---:|---:|---:|---:|---:|---:|---:|
| Dense baseline | 35 | 44.29% | 90.58% | 95.65% | 100% | 88.57% | 3.87 s |
| Hybrid retrieval | 30 | 63.33% | 97.42% | 100% | 100% | 96.67% | 3.72 s |
| + Completeness prompt | 65 | 68.46% | 96.36% | 100% | 100% | 95.38% | 4.48 s |
| + 15-chunk context (selected) | 56 | **79.46%** | **98.91%** | 99.04% | 100% | 98.21% | 4.41 s |
| + Reranked augmentation | 54 | 82.41% | 97.53% | 99.02% | 100% | 100% | 4.91 s |
| + Higher reasoning (vs. 15 chunks) | 48 | 82.29% | 97.30% | 98.40% | 100% | 97.92% | 7.44 s |

These are per-run aggregates on different successfully judged subsets; controlled paired comparisons and selection decisions are in the [evaluation methodology](EVALUATION_METHODOLOGY.md). Higher reasoning and reranked augmentation were not selected.

**Extended evaluation:** 150 test-partition questions attempted, 99 valid judgments (66% coverage): 75.76% correctness, 96.45% faithfulness, 97.66% citation support, 100% citation validity and 97.98% appropriate abstention. Automated quality scores exclude unjudged cases.

Citation validity checks that source IDs exist; citation support measures whether cited evidence supports the claim. No separate citation-accuracy metric was computed.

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

## 📂 Dataset and selected configuration

[EnterpriseRAG-Bench](https://huggingface.co/datasets/onyx-dot-app/EnterpriseRAG-Bench): 511,962 source records across nine enterprise platforms. The indexed 10,000-record evidence-aware subset includes all 722 annotated evidence IDs; this is not the official full-corpus leaderboard. The benchmark uses 350 development and 150 test-partition questions.

| Component | Selected configuration |
|---|---|
| Chunking | Normalized fixed windows: 384 tokens, 48 overlap |
| Metadata | Title and source type in both retrieval branches |
| Embeddings | BGE-small-en-v1.5 (384 dimensions) + BM25 |
| Retrieval | Weighted RRF 25:75 (dense:BM25), top 50 per branch, k=60 |
| Context | 15 chunks, max 3 per document, exact-text deduplication, 5,760-token content budget |
| Generation | GPT-OSS-120B, completeness prompt, default reasoning |
| Evaluation | Independent DeepSeek V4.1 Flash judge; citation validation |

Source-aware chunking at a 50% boundary threshold produced 51,940 chunks and 72.09% development Recall@5; normalized fixed chunking produced 46,705 chunks and 73.47% Recall@5. See the [methodology](EVALUATION_METHODOLOGY.md) for the full ablation.

## ⚡ Engineering and reliability

- Deterministic corpus and point IDs, pinned revisions, batched indexing and verified manifests.
- Structured cited answers, abstention, checkpointed evaluation and budget accounting.
- 245 passing regression tests, Ruff, GitHub Actions CI and scheduled service-health monitoring.

## 🚀 Deployment

[Live application](https://huggingface.co/spaces/ashwini786/enterprise-rag-system) provides dense and hybrid modes, optional source filtering, cited answers, evidence excerpts, ranked retrieval, selected context and live metrics.

Hugging Face Spaces uses Python 3.12.12, Gradio and CPU-first embedding inference. Qdrant Cloud and Qubrid provide external search and generation. Public requests are limited to 50 per process-local day, 1,000 characters per question and concurrency 1.

## 📁 Repository

| Path | Purpose |
|---|---|
| `src/enterprise_rag/` | Core ingestion, indexing, retrieval, generation and evaluation |
| `app.py` | Interactive Gradio application |
| `configs/` | Versioned pipeline settings |
| `scripts/`, `notebooks/` | Reproduction workflows |
| `tests/` | Regression tests |
| [Evaluation methodology](EVALUATION_METHODOLOGY.md) | Full ablation history and benchmark protocols |
| [Failure log](FAILURE_LOG.md) | Technical findings and decisions |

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

Corpus preparation and indexing reproduction instructions are in the [evaluation methodology](EVALUATION_METHODOLOGY.md).

## 🔮 Future work

- Improve paraphrased-query retrieval with adaptive fusion, query rewriting and parent-document or late chunking. Title/source metadata enrichment is already implemented.
- Improve multi-document completeness with evidence-aware selection and hierarchical synthesis.
- Validate conflict resolution using explicit supersession signals when chronology or authority is established.
- Extend evaluation coverage and validate candidate improvements on a fresh independent benchmark.

## License

[MIT](LICENSE)
