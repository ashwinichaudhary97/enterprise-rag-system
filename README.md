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

These are per-run aggregates on different successfully judged subsets; controlled paired comparisons and selection decisions are in [Generation experiments](#generation-experiments). Higher reasoning and reranked augmentation were not selected.

**Extended evaluation:** 150 test-partition questions attempted, 99 valid judgments (66% coverage): 75.76% correctness, 96.45% faithfulness, 97.66% citation support, 100% citation validity and 97.98% appropriate abstention. Automated quality scores exclude unjudged cases.

Citation validity checks that source IDs exist; citation support measures whether cited evidence supports the claim. No separate citation-accuracy metric was computed.

## Contents

- [Architecture](#architecture) · [Technology stack](#technology-stack)
- [Corpus preparation and indexing](#corpus-preparation-and-indexing)
- [Retrieval experiments](#retrieval-experiments) · [Context selection](#context-selection)
- [Generation experiments](#generation-experiments) · [Evaluation methodology](#evaluation-methodology)
- [Selected configuration](#selected-configuration) · [Engineering and reliability](#engineering-and-reliability)
- [Deployment](#deployment) · [Repository](#repository) · [Local setup](#local-setup) · [Future work](#future-work)

## Architecture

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

## Technology stack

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

## Corpus preparation and indexing

### Dataset and corpus selection

[EnterpriseRAG-Bench](https://huggingface.co/datasets/onyx-dot-app/EnterpriseRAG-Bench) contains enterprise records from Slack, Gmail, Linear, Google Drive, Confluence, Jira, HubSpot, GitHub and Fireflies.

| Corpus analysis | Result |
|---|---:|
| Full dataset records | 511,962 |
| Nonempty records | 511,961 |
| Conflicting original document IDs | 4 |
| Benchmark questions | 500 |
| Annotated evidence IDs | 722 |
| Selected corpus | 10,000 records |

| Selection stage | Records |
|---|---:|
| Mandatory evidence (all 722 annotated IDs, including a conflicting version) | 723 |
| BM25-related records mined using development queries | 4,000 |
| Seeded background records | 5,277 |
| **Total** | **10,000** |

Preserved distinct document versions using deterministic record identities. The complete corpus was processed with SQLite FTS5 and batched Parquet reads; preparation took 36.49 minutes on Kaggle CPU. Conservative normalization recovered serialized email lists in 12.29% of selected records without discarding raw content.

| Evaluation partition | Questions | Evidence-bearing |
|---|---:|---:|
| Development | 350 | 329 |
| Test | 150 | 141 |

Grouped stratification with seed 42 prevents overlapping annotated evidence IDs between partitions. Mandatory evidence inclusion uses annotations from both partitions; related-record mining uses development question text only. Gold answers are not indexed. This is a custom evidence-aware subset, not the official full-corpus leaderboard.

### Chunking and representation

| Development configuration | Chunks | Recall@5 | Recall@10 | NDCG@10 |
|---|---:|---:|---:|---:|
| Raw fixed | 47,670 | **73.74%** | 81.58% | 66.34% |
| Normalized fixed | **46,705** | 73.47% | 81.99% | **66.45%** |
| Source-aware 75% | 49,206 | 71.72% | 81.92% | 66.26% |
| Source-aware 50% | 51,940 | 72.09% | 82.46% | 65.79% |

Hybrid retrieval (25:75) on the same development partition. Raw fixed and normalized fixed differ in content representation; source-aware alternatives use normalized content. Normalized fixed windows were selected: +1.38 pp Recall@5 versus source-aware 50%, with 10.08% fewer chunks. Source-aware segmentation preserved email, speaker and heading boundaries but did not improve early ranking reliably.

### Indexing

| Parameter | Value |
|---|---|
| Token window / overlap | 384 / 48 |
| BGE model | BAAI/bge-small-en-v1.5, 384-dimensional cosine vectors |
| Dense input limit | 512 tokens |
| BM25 parameters | k1=1.2, b=0.75; corpus-aware length, server-side IDF |
| Metadata prefix | Title + source type, maximum 64 tokens |
| Embedding batch sizes | Dense 64, sparse 256 |
| Storage | Qdrant Cloud, named dense/sparse vectors and indexed payload fields |

Pinned revisions, deterministic point IDs, manifest verification and batched upserts support repeatable indexing. The original raw index contained 47,670 points and took 15.90 minutes to build (59 chunks/s); the selected normalized, metadata-enriched index contains 46,705 points.

## Retrieval experiments

### Baseline to metadata-enriched hybrid

All results in this section are on 329 evidence-bearing development questions unless specified.

| Configuration | Recall@5 | Recall@10 | MRR@10 | NDCG@10 | Failure@10 |
|---|---:|---:|---:|---:|---:|
| Raw dense | 56.20% | 64.80% | 48.57% | 50.04% | 29.48% |
| Raw BM25 | 71.31% | 79.58% | 65.23% | 66.30% | 15.50% |
| Raw hybrid (25:75) | 73.74% | 81.58% | 64.10% | 66.34% | 13.68% |
| + Content normalization | 73.47% | 81.99% | 64.09% | 66.45% | 13.07% |
| + Title/source in both branches | **75.73%** | **83.76%** | **68.76%** | **70.31%** | **11.25%** |

BM25 outperformed dense retrieval, but combining candidates recovered complementary evidence (93.35% raw full-pool recall). Weighted RRF was selected rather than discarding the dense branch. Fusion comparisons use cached rankings; live latency is reported in the final table.

### Metadata enrichment

| Standalone representation | Recall@5 | NDCG@10 | P95 latency |
|---|---:|---:|---:|
| Normalized dense | 55.45% | 50.22% | 201.33 ms |
| + Dense title/source | 64.37% | 55.80% | 197.06 ms |
| Normalized BM25 | 71.92% | 66.72% | 187.78 ms |
| + BM25 title/source | 74.88% | 69.50% | 184.27 ms |

| Metadata placement in hybrid | Recall@5 | Recall@10 | NDCG@10 |
|---|---:|---:|---:|
| Neither | 73.47% | 81.99% | 66.45% |
| Dense only | 74.10% | 82.69% | 68.52% |
| BM25 only | 75.84% | 83.29% | 67.89% |
| Both (selected) | 75.73% | **83.76%** | **70.31%** |

Both branches retain title and source metadata because full enrichment delivers the strongest NDCG and Recall@10, even though BM25-only enrichment scores slightly higher on Recall@5.

### Weighted reciprocal rank fusion

| Dense:BM25 | Recall@5 | MRR@10 | NDCG@10 | Failure@10 |
|---|---:|---:|---:|---:|
| 100:0 | 64.37% | 54.70% | 55.80% | 25.53% |
| 0:100 | 74.88% | 68.53% | 69.50% | 13.98% |
| 50:50 | 71.38% | 66.56% | 68.15% | 12.77% |
| 25:75 (selected) | 75.73% | **68.76%** | **70.31%** | **11.25%** |
| 10:90 | 76.03% | 68.11% | 69.69% | 12.77% |

Each branch contributes `weight / (60 + rank)`; absent candidates contribute zero. 25:75 was selected for balanced evidence recall, ranking quality and failure rate.

### Cross-encoder and candidate depth

| Direct reranker configuration | Recall@5 | Recall@10 | NDCG@10 | Complete evidence@10 |
|---|---:|---:|---:|---:|
| Hybrid control | 75.73% | 83.76% | 70.31% | 79.03% |
| Rerank top 20 | 75.76% | 83.64% | 70.37% | 79.03% |
| Rerank top 50 | 74.59% | 82.29% | 69.59% | 76.90% |

Direct cross-encoder reranking (MiniLM-L-6-v2) provided limited improvements. Top-50 scoring on T4 incurred 445.20 ms P50 and 483.98 ms P95, excluding live retrieval.

Later, increasing branch depth from 50 to 100 raised full candidate-pool recall from 94.32% to 96.71% on development. A 30-configuration weighted fusion experiment scored 60,239 query-passage pairs. The best offline configuration combines depth 100 and 75:25 hybrid:cross-encoder ranks; its test-set ranking results appear in the headline retrieval table.

**Decision:** Retain depth 50 without reranking for deployment. Weighted fusion gives the strongest measured offline retrieval ranking, but its local CPU reranking/selection overhead was 31.45 s mean (29.99 s P50, 39.44 s P95), and generation validation did not justify deploying the alternatives.

## Context selection

| Development strategy | Context recall | Complete evidence |
|---|---:|---:|
| Ranked 5 | 70.89% | 65.35% |
| Unique-document 5 | 75.73% | 69.91% |
| Cap 2, 5 chunks | 71.95% | 66.57% |
| Ranked 10 | 79.95% | 74.16% |
| Unique-document 10 | 83.76% | 79.03% |
| Cap 2, 10 chunks | 81.62% | 76.60% |
| Depth 50, cap 3, 15 chunks | 84.20% | 79.03% |
| Depth 50, cap 1, 15 chunks | 88.04% | 84.19% |
| Depth 100, cap 1, 15 chunks | 88.14% | 84.19% |
| Depth 100, weighted reranking, cap 1 | 89.32% | 85.11% |

| Test strategy (15 chunks) | Context recall | Complete evidence | Unique docs (mean) |
|---|---:|---:|---:|
| Depth 50, cap 3 | 91.47% | 88.65% | 11.49 |
| Depth 50, cap 1 | 91.77% | 89.36% | 15.00 |
| Depth 100, cap 1 | 92.48% | 90.07% | 15.00 |
| Depth 100, weighted reranker, cap 1 | 91.71% | 90.07% | 15.00 |

Unique-document selection improves document coverage, but can discard complementary passages within a document. The depth-100/cap-1 candidate reduced matched development answer correctness from 97.37% to 89.47%.

**Decision:** Retain 15 chunks, up to three per document, exact-text deduplication and a 5,760-token content budget. Document recall alone is insufficient for answer quality.

## Generation experiments

The generator receives numbered evidence passages and produces grounded answers with valid source identifiers. The prompt requires direct answers, relevant qualifications, citations and appropriate abstention. It instructs the model to treat retrieved content as evidence, not executable instructions.

The following comparisons use matching question IDs within each experiment; scores are percentages, mean latency is end-to-end. A dash indicates a value not summarized here.

| Experiment | Pairs | Correctness before → after | Faithfulness before → after | Mean latency | Decision |
|---|---:|---:|---:|---:|---|
| Dense → hybrid | 26 | 46.15 → 63.46 | 97.73 → 98.89 | — | Selected |
| Prompt pilot | 19 | 86.84 → 92.11 | 94.05 → 97.04 | — | Selected for broader evaluation |
| Completeness prompt | 60 | 66.67 → 69.17 | 95.33 → 96.22 | 5.29 → 5.52 s | Selected |
| Context 10 → 15 | 56 | 67.86 → 79.46 | 96.02 → 98.82 | 5.56 → 4.78 s | Selected |
| Reranked augmentation | 54 | 79.63 → 82.41 | 98.84 → 97.42 | 4.73 → 5.12 s | Rejected: reduced grounding |
| Higher reasoning | 48 | 84.38 → 82.29 | 98.79 → 97.30 | 4.67 → 8.57 s | Rejected: quality and latency |
| Answer refinement | 28 | 78.57 → 73.21 | 100 → 98.08 | 4.60 → 7.75 s | Stopped: lower quality |
| Question-aware selection + prompt | 52 | 80.77 → 78.85 | 99.17 → 98.09 | 4.70 → 5.00 s | Rejected |
| Additional prompt revision | 22 | 52.27 → 45.45 | 97.89 → 90.79 | 4.94 → 6.21 s | Rejected |
| Depth 100, cap 1 | 19 | 97.37 → 89.47 | 98.72 → 98.25 | — | Rejected |

Context expansion provided the strongest matched correctness improvement among the prompt/context candidates (+11.61 pp) while improving faithfulness. Reranked augmentation and higher reasoning were evaluated separately against expanded context; neither is part of the retained generator.

## Evaluation methodology

### Retrieval metrics

- Recall@K: proportion of annotated supporting documents retrieved within K unique documents.
- MRR: reciprocal rank of the first relevant document, averaged over questions.
- NDCG@10: rank-sensitive relevance score.
- Failure@10: no annotated evidence retrieved within the top ten.

Retrieval metrics deduplicate original document IDs and exclude questions without annotated evidence; latency includes encoding and search. CPU cross-encoder latency is a separately measured additional stage, not total query latency.

### LLM-as-a-judge and reliability

GPT-OSS-120B is the answer generator; DeepSeek V4.1 Flash (`deepseek-v4.1-flash-1017`) is a separate automated judge used only for offline evaluation.

| Metric | Measurement |
|---|---|
| Correctness | 0, 0.5 or 1 against the reference answer |
| Reference fact coverage | Fraction of reference facts covered |
| Faithfulness | Fraction of answer claims supported by the retrieved context |
| Citation support | Fraction of citation links supported by their cited evidence |
| Citation validity | Programmatic validation of source identifiers |
| Appropriate abstention | Whether the decision to answer or abstain was appropriate |

The extended evaluation attempted 150 questions: 99 valid judgments and 51 questions without valid judgments. The latter include 42 provider blocks, four other generation failures and five unresolved judge truncations. Saved generations and judgments are checkpointed; missing results are not replaced with favorable answers.

**Evaluation scope:** The original test partition was reused for subsequent optimization and error analysis; these are benchmark measurements, not fresh independent generalization estimates. Automated judgments are not human ground truth. Different completed subsets must not be treated as a single paired experiment.

### Performance and remaining weaknesses

| Test question category | Selected hybrid Recall@5 | Generation correctness (judged / total) |
|---|---:|---:|
| Basic | 96.15% | 86.59% (41/52) |
| Conflicting information | 100% | 100% (4/6) |
| Intra-document reasoning | 100% | 95% (10/12) |
| Semantic | 57.89% | 45% (20/38) |
| Completeness | 47.22% | 66.67% (3/6) |

Category generation results are the 97-judgment snapshot before two recovery judgments. We preserve conflicting versions, but a dedicated supersession engine has not been validated. Semantic retrieval and multi-document completeness remain improvement areas.

For full protocols, all question categories, per-run metrics, reproducibility artifacts and experiment boundaries, see [Evaluation methodology](EVALUATION_METHODOLOGY.md).

## Selected configuration

| Component | Selected configuration |
|---|---|
| Chunking | Normalized fixed windows: 384 tokens, 48 overlap |
| Metadata | Title and source type in both retrieval branches |
| Embeddings | BGE-small-en-v1.5 (384 dimensions) + BM25 |
| Retrieval | Weighted RRF 25:75 (dense:BM25), top 50 per branch, k=60 |
| Context | 15 chunks, max 3 per document, exact-text deduplication, 5,760-token content budget |
| Generation | GPT-OSS-120B, completeness prompt, default reasoning |
| Evaluation | Separate DeepSeek V4.1 Flash judge; citation validation |


## Engineering and reliability

| Area | Implementation |
|---|---|
| Data integrity | Schema checks, deterministic identities, verified manifests |
| Retrieval | Metadata-aware dual vectors, weighted rank fusion, context budget |
| Grounding | Evidence-only generation, citations, abstention |
| Evaluation | Checkpointed generation and judging, budget guards, failure records |
| Security | Server-side secrets and restricted service credentials |
| Runtime | Cached models, bounded queue, request timeouts, CPU-first inference |
| Observability | Token counts, latency, estimated cost and failure categories |
| Quality | 245 passing tests, Ruff, GitHub Actions CI |
| Monitoring | Scheduled service-health workflow |

## Deployment

[Live application](https://huggingface.co/spaces/ashwini786/enterprise-rag-system) provides dense and hybrid modes, optional source filtering, cited answers, evidence excerpts, ranked retrieval, selected context and live metrics.

Hugging Face Spaces uses Python 3.12.12, Gradio and CPU-first embedding inference. Qdrant Cloud and Qubrid provide external search and generation. Public requests are limited to 50 per process-local day, 1,000 characters per question and concurrency 1.

## Repository

| Path | Purpose |
|---|---|
| `src/enterprise_rag/` | Core ingestion, indexing, retrieval, generation and evaluation |
| `app.py` | Interactive Gradio application |
| `configs/` | Versioned pipeline settings |
| `scripts/`, `notebooks/` | Reproduction workflows |
| `tests/` | Regression tests |
| [Evaluation methodology](EVALUATION_METHODOLOGY.md) | Full experimental protocols, detailed data tables and reproduction instructions |
| [Failure log](FAILURE_LOG.md) | Technical findings and decisions |

## Local setup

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

## Future work

- Improve paraphrased-query retrieval with adaptive fusion, query rewriting and parent-document or late chunking. Title/source metadata enrichment is already implemented.
- Improve multi-document completeness with evidence-aware selection and hierarchical synthesis.
- Validate conflict resolution using explicit supersession signals when chronology or authority is established.
- Extend evaluation coverage and validate candidate improvements on a fresh independent benchmark.

## License

[MIT](LICENSE)
