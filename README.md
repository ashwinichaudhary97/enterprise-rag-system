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

End-to-end enterprise question answering using a 10,000-record evidence-aware subset of EnterpriseRAG-Bench, dense and sparse retrieval, weighted rank fusion, document-aware context selection and grounded generation with source citations.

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

Per-run generation results:

| Configuration | Correctness | Faithfulness | Citation support | Citation validity | Appropriate abstention | P50 E2E |
|---|---:|---:|---:|---:|---:|---:|
| Dense baseline | 44.29% | 90.58% | 95.65% | 100% | 88.57% | 3.87 s |
| Hybrid retrieval | 63.33% | 97.42% | 100% | 100% | 96.67% | 3.72 s |
| + Completeness prompt | 68.46% | 96.36% | 100% | 100% | 95.38% | 4.48 s |
| **+ 15-chunk context (selected)** | 79.46% | 98.91% | 99.04% | 100% | 98.21% | 4.41 s |
| + Reranked augmentation | 82.41% | 97.53% | 99.02% | 100% | 100% | 4.91 s |
| + Higher reasoning (vs. 15 chunks) | 82.29% | 97.30% | 98.40% | 100% | 97.92% | 7.44 s |

For detailed analysis, experimental comparisons and configuration selection, see [Generation Evaluation](#generation-evaluation).

## Contents

1. [System Architecture](#architecture)
2. [Technology Stack](#technology-stack)
3. [Corpus Analysis & Preparation](#corpus-analysis)
4. [Chunking & Indexing](#corpus-indexing)
5. [Baseline & Hybrid Retrieval](#baseline-retrieval)
6. [Metadata Enrichment](#metadata-experiment)
7. [Cross-Encoder Reranking](#reranking-experiment)
8. [Context Selection](#context-selection)
9. [Retrieval Depth Optimization](#retrieval-depth-optimization)
10. [Generation Experiments](#generation-evaluation)
11. [Evaluation Methodology](#evaluation-methodology)
12. [Final Configuration & Validation](#final-configuration-validation)
13. [Deployment & Engineering](#deployment)
14. [Repository & Local Setup](#repository)
15. [Future Work](#future-work)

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
| Hallucination mitigation | Evidence-grounded generation, structured citation validation and abstention when evidence is insufficient |
| Custom evaluation harness | Automated retrieval and generation benchmarking, LLM-as-a-judge scoring, checkpoint recovery, budget guards and failure records |
| Security | Server-side secrets and restricted service credentials |
| Runtime | Cached models, bounded queue, request timeouts, CPU-first inference |
| Observability | Token counts, latency, estimated cost and failure categories |
| Quality | 245 passing tests, Ruff, GitHub Actions CI |
| Monitoring | Scheduled service-health workflow |

## Evaluation methodology

Custom Python evaluation harness for automated retrieval and generation benchmarking, programmatic citation validation, matched-question ablations, persistent checkpoint recovery and reproducible experiment tracking. Complete experimental history, selection decisions and reproduction instructions are documented below. Later sections supersede historical coverage statements.

**Evaluation scope:** The benchmark uses a custom, evidence-aware 10,000-record subset and a 350/150 development/test partition. The original test partition was reused for subsequent optimization and error analysis; reported results on it are not fresh independent generalization estimates. The initial deployed retrieval configuration was frozen before its original test evaluation. Generation metrics are conditional on successful automated judgments; unjudged requests are not silently counted as correct. Paired comparisons are preferred for selection decisions.

## Experimental decisions at a glance

| Step | Change | Measured result | Decision |
|---|---|---|---|
| Corpus identities | Deterministic record IDs | All 722 evidence IDs preserved across 723 mandatory records | Selected; preserve conflicting versions |
| Raw dense → BM25 | Sparse lexical retrieval | Dev Recall@5 56.20% → 71.31% | Retain both branches |
| Dense/BM25 → weighted hybrid | RRF 25:75 | Dev Recall@5 73.74% on raw chunks | Selected |
| Content normalization | Normalize serialized email content | Dev Recall@10 81.58% → 81.99%; chunks 47,670 → 46,705 | Selected |
| Source-aware chunking | 50% / 75% boundaries | Dev Recall@5 72.09% / 71.72% vs. 73.47% normalized fixed | Rejected |
| Metadata enrichment | Add title/source to both branches | Dev MRR@10 64.09% → 68.76%; NDCG@10 66.45% → 70.31% | Selected |
| RRF weight alternatives | Dense:BM25 50:50 / 10:90 | Dev Recall@5 71.38% / 76.03%; selected 25:75 achieves 75.73% with lower failure than both | Select 25:75 for balanced ranking |
| Direct cross-encoder | Top 20 / 50 | Dev Recall@5 75.76% / 74.59% vs. 75.73% | Not deployed |
| Expanded context | 10 → 15 chunks, cap 3 | Matched correctness 67.86% → 79.46% | Selected |
| Depth 100 + weighted CE | 75:25 hybrid:semantic ranks | Test Recall@5 85.39%; CPU reranking P50 29.99 s | Best offline ranking, not deployed |
| Depth 100 + cap 1 | Lightweight context diversity | Test context recall 92.48% vs. 91.47%; dev matched correctness 97.37% → 89.47% | Rejected for generation |

## Corpus Analysis

### Dataset

The analysis uses the documents and questions from
EnterpriseRAG-Bench.

- Dataset revision: `69916e31c68aa5963c00248fd7f0bc12d04fd235`
- Declared dataset license: MIT
- Both source Parquet files were verified against their published SHA-256 hashes.
- The complete corpus was analyzed on Kaggle using batched Parquet reads.

### Corpus quality

| Metric | Count |
| --- | ---: |
| Enterprise sources | 9 |
| Empty content records | 1 |
| Conflicting document IDs | 4 |

Four original document IDs identify pairs of distinct records.
One of these IDs is referenced by the benchmark evidence annotations.
Discarding conflicting records solely by original ID could remove useful
information.

The initial unique-ID analysis retained the first valid record per ID.
The subsequent token analysis included all nonempty records.

### Benchmark evidence coverage

The benchmark contains 500 questions, of which 470 have annotated
supporting document IDs.

All 722 required original document IDs were found in the full corpus.
These correspond to 723 records when both versions of the conflicting
evidence ID are retained.

The remaining 30 questions have no annotated supporting document IDs.
This does not establish that they are unanswerable.

The benchmark split contains 350 development questions and 150 held-out
test questions, with no shared question IDs or annotated evidence IDs.

### Source distribution

Slack and Gmail account for approximately 79.5% of the unique-ID corpus.

Confluence and Jira account for approximately 2.2% of the corpus but
contain approximately 46% of the annotated supporting document IDs
in the initial unique-ID analysis.

This imbalance makes unrestricted random corpus sampling unsuitable
for reliably preserving benchmark evidence.

### Content serialization

The corpus contains ordinary multiline text, escaped newline sequences,
serialized email threads, technical documentation, structured issue
descriptions and conversation transcripts.

Approximately 95.52% of Gmail records contain escaped newlines without
actual newline characters. Only 16.41% of Gmail records were successfully
identified as JSON lists of strings.

JSON parsing failures do not necessarily indicate corrupted content.

Triple-backtick markers occur in approximately 73.24% of Slack records.
Technical formatting should therefore not be treated as disposable noise.

### Token analysis

Token lengths were measured using the tokenizer for
`BAAI/bge-small-en-v1.5`, pinned to revision
`5c38ec7c405ec4b44b94cc5a9bb96e735b38267a`.

| Metric | Result |
| --- | ---: |
| Raw content tokens | 682,361,206 |
| Candidate normalized content tokens | 650,475,978 |
| Token reduction | 4.67% |
| Median normalized document tokens | 1,144 |
| Mean normalized document tokens | 1,270.56 |
| Estimated records exceeding the model limit | 94.72% |
| Maximum metadata tokens | 2,971 |

The embedding model supports sequences of up to 512 tokens, including
special tokens. Most documents therefore require chunking.

The candidate normalization strategy recovered document structure and
reduced token counts. Its semantic preservation has not been established
for every affected record.

### Indexing resource estimates

Fixed-window chunk counts were estimated using measured normalized
content lengths and separately measured metadata lengths.

| Content budget | Overlap | Estimated chunks | Dense storage (GiB) |
| ---: | ---: | ---: | ---: |
| 256 | 32 | 3,082,824 | 4.410 |
| 384 | 48 | 2,116,381 | 3.028 |
| 480 | 50 | 1,706,748 | 2.442 |

These estimates exclude 484 records with unsupported metadata lengths.
Storage estimates include only 384-dimensional float32 dense vectors,
not sparse indexes, payloads or vector database overhead.

### Limitations

- Evidence coverage is measured using original document IDs.
- One annotated evidence ID refers to conflicting records.
- Representative document inspection used small samples per source.
- Normalization was exploratory rather than a validated production policy.
- Content and metadata token counts were measured separately.
- Chunk counts are estimates rather than actual indexed chunk counts.
- Subset storage estimates use average full-corpus chunk counts.
- No retrieval or answer generation performance was measured in this analysis.

### Reproduction

The analysis notebook is available at
[`notebooks/01_corpus_analysis.ipynb`](notebooks/01_corpus_analysis.ipynb).

Aggregate results and dataset provenance are available in
[`results/eda/`](results/eda/).

Detailed per-record statistics are retained separately from the Git
repository.

## Corpus Preparation

### Overview

The initial retrieval corpus contains 10,000 records selected from
Onyx EnterpriseRAG-Bench. The preparation pipeline preserves all
annotated evidence while including related documents and randomly
sampled background records.

The implementation uses batched Parquet ingestion, deterministic
record identities, conservative email normalization, and SQLite FTS5
for full-corpus lexical candidate mining.

### Corpus Construction

The selection process consists of three steps:

1. Include every record associated with a required evidence document ID.
2. Mine related records using BM25 over the full corpus and development
   questions, with round-robin selection across candidate lists.
3. Fill the remaining capacity using seeded reservoir sampling.

Held-out question text, gold answers, and answer facts are not used
for candidate mining or included in the retrieval corpus.

| Selection category | Records |
| --- | ---: |
| Mandatory evidence | 723 |
| BM25-related | 4,000 |
| Random background | 5,277 |
| Total | 10,000 |

### Full-Corpus Processing

| Metric | Count |
| --- | ---: |
| Invalid records | 1 |
| Duplicate record identities | 0 |
| Conflicting document IDs | 4 |

Conflicting document versions are preserved using deterministic record
identities while retaining their original document IDs.

### Selected Corpus

The selected corpus contains 10,000 unique record identities and
9,999 unique original document IDs. Both versions of one conflicting
mandatory evidence document are retained.

| Source | Records | Share |
| --- | ---: | ---: |
| Slack | 3,913 | 39.13% |
| Gmail | 1,832 | 18.32% |
| Linear | 1,164 | 11.64% |
| Google Drive | 998 | 9.98% |
| Confluence | 643 | 6.43% |
| Jira | 538 | 5.38% |
| HubSpot | 431 | 4.31% |
| GitHub | 316 | 3.16% |
| Fireflies | 165 | 1.65% |

Source distributions emerge from the selection process rather than
explicit source balancing.

### Evidence Coverage

| Metric | Count |
| --- | ---: |
| Benchmark questions | 500 |
| Required evidence document IDs | 722 |
| Questions with complete annotated evidence | 470 |
| Questions with partial evidence | 0 |
| Questions with missing evidence | 0 |
| Questions without annotated evidence | 30 |

All required evidence document IDs are present in the selected corpus.

Complete corpus-level evidence coverage does not imply successful
retrieval or correct generated answers. Questions without annotated
evidence are not necessarily unanswerable.

### Normalization

Original content is preserved alongside normalized content.
Normalization is restricted to recognized serialized email lists.

| Method | Full corpus | Selected corpus |
| --- | ---: | ---: |
| Unchanged | 431,955 | 8,771 |
| JSON email list | 18,522 | 252 |
| Python email list | 61,484 | 977 |

Normalization affected 12.29% of selected records. Its effect on
retrieval quality has not yet been established.

### Execution Performance

The preparation pipeline was executed on a Kaggle CPU environment
using the project's locked Python 3.11.9 environment.

| Metric | Observed value |
| --- | ---: |
| Total preparation time | 36.49 min |
| Document processing | 3.22 min |
| FTS5 construction and verification | 6.09 min |
| Corpus selection and mining | 26.79 min |
| Full-corpus SQLite index | 6.385 GiB |
| Exported corpus Parquet | 46.169 MiB |
| Selected records CSV | 1.877 MiB |
| Available disk before execution | 19.00 GiB |
| Available disk after execution | 11.25 GiB |

Stage timings are derived from execution log timestamps and are
approximate. Corpus selection and mining accounted for approximately
73.4% of total execution time.

The SQLite index is an intermediate preparation artifact, not the
runtime retrieval index.

### Reproducibility

- Dataset: `onyx-dot-app/EnterpriseRAG-Bench`
- Dataset revision: `69916e31c68aa5963c00248fd7f0bc12d04fd235`
- Preparation commit: `2b5532a2a7b0749fc3680bc202f921b34b26de66`
- Corpus size: 10,000 records
- Related record count: 4,000
- Selection seed: 42
- BM25 candidate depth: 100
- BM25 title weight: 2.0
- BM25 content weight: 1.0

The exported Parquet and selection CSV were independently checked
against their manifest, including SHA-256 hashes, file sizes,
record uniqueness, metadata consistency, and evidence coverage.

The corpus archive was also verified after downloading it locally.

Reproduction resources:

- [Preparation script](scripts/prepare_dataset.py)
- [Preparation notebook](notebooks/02_corpus_preparation.ipynb)
- [Configuration](configs/default.yaml)
- [Dataset provenance](results/eda/dataset_provenance.json)
- [Benchmark split](data/manifests/benchmark_split.json)
- [Corpus manifest](data/manifests/corpus_10000_manifest.json)
- [Selected record manifest](data/manifests/corpus_10000_records.csv)
- [Full-corpus analysis](#corpus-analysis)

The selected corpus is stored separately from the Git repository.

### Limitations

This is a custom evidence-aware subset, not the official full-corpus
EnterpriseRAG-Bench evaluation.

Mandatory evidence inclusion uses annotations from both development
and test questions. Related-record mining uses development question
text only, which may introduce differences in retrieval difficulty
between the two splits.

BM25-based selection may influence comparisons between lexical and
semantic retrieval methods. Background and related records may also
contain valid evidence not captured by the benchmark annotations.

Original document IDs cannot distinguish conflicting document
versions, which limits version-specific evidence evaluation.

The reported statistics establish corpus integrity and annotated
evidence coverage, not retrieval accuracy or generation quality.

## Corpus Indexing

### Configuration

- Corpus: 10,000 records from the prepared EnterpriseRAG-Bench subset.
- Chunking: fixed 384-token windows with 48-token overlap.
- Dense embeddings: BAAI/bge-small-en-v1.5, 384 dimensions.
- Sparse embeddings: FastEmbed BM25 with corpus-specific average
  chunk length and Qdrant server-side IDF.
- Storage: Qdrant Cloud with named dense and sparse vectors.
- Compute: one NVIDIA Tesla T4 GPU on Kaggle.

### Results

| Metric | Result |
|---|---:|
| Indexed records | 10,000 |
| Indexed chunks | 47,670 |
| Exact Qdrant point count | 47,670 |
| Indexing throughput | 59 chunks/sec |
| Total pipeline time | 15.90 min |

Both dense and sparse retrieval passed functional smoke tests.
Retrieval quality is not established by these checks.

### Implementation

The indexing pipeline verifies the prepared corpus against its
versioned manifest, persists token-aware chunks as Parquet, and
generates dense and sparse representations in bounded batches.

Configuration-specific collection names and deterministic point
IDs support repeatable indexing without duplicate points.
Document identities and source metadata are retained for
retrieval evaluation and filtering.

One chunk produced an empty sparse representation and was
indexed using its dense vector only.

### Reproduction

The indexing script is `scripts/build_index.py`.
The execution workflow is in `notebooks/03_corpus_indexing.ipynb`.

Versioned artifacts:

- [Chunk manifest](data/manifests/chunks_10000_manifest.json)
- [Index manifest](data/manifests/index_10000_manifest.json)
- [Index verification](data/manifests/index_10000_verification.json)

The manifests record the corpus hash, configuration, model
revision, dependency lock hash, chunk artifact hash and BM25
resource hashes.

Re-execution can reuse verified chunks and repeat deterministic
upserts. Previously uploaded batches are not skipped.

## Baseline Retrieval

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

### Retrieval metrics

- Recall@K: proportion of annotated supporting documents retrieved within K unique documents.
- MRR: reciprocal rank of the first relevant document, averaged over questions.
- NDCG@10: rank-sensitive relevance score.
- Failure@10: no annotated evidence retrieved within the top ten.

Retrieval metrics deduplicate original document IDs and exclude questions without annotated evidence; latency includes encoding and search. CPU cross-encoder latency is a separately measured additional stage, not total query latency.

### Configuration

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

### Results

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

### Error Analysis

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

#### Candidate Complementarity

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

### Reproducibility

- Benchmark implementation: commit `95c9f7c`.
- [Evaluation notebook](notebooks/04_baseline_retrieval.ipynb)
- [Index manifest](data/manifests/index_10000_manifest.json)
- [Run manifest](results/runs/baseline_10000/run_manifest.json)
- [Aggregate results](results/runs/baseline_10000/retrieval_summary.csv)
- [Per-question results](results/runs/baseline_10000/per_question.csv)

The benchmark uses a custom evidence-aware corpus rather than the
official full-corpus evaluation. Development-question BM25 mining
influences corpus composition.

Candidate rankings were cached with document and chunk identities,
ranks, and scores. The cache is retained separately from the repository,
with its SHA256 recorded in the run manifest.

## Chunking Experiment

### Method

Compared fixed token windows with source-aware structural
boundary selection using normalized content, 384-token
chunks, and 48-token overlap.

Source-aware chunking recognizes email headers, speaker
boundaries, transcript timestamps, section headings, and
paragraphs. Two minimum boundary fractions (0.75 and 0.50)
were evaluated.

All configurations used the same 10,000-record corpus,
embedding model, BM25 implementation, development split,
and candidate depth of 50 chunks per retrieval branch.

### Results

Weighted RRF with dense/sparse weights of 0.25/0.75:

| Strategy | Chunks | Recall@5 | Recall@10 | MRR@5 | nDCG@10 |
|---|---:|---:|---:|---:|---:|
| Normalized fixed | 46,705 | 73.47% | 81.99% | 0.6326 | 0.6645 |
| Source-aware 75% | 49,206 | 71.72% | 81.92% | 0.6265 | 0.6626 |
| Source-aware 50% | 51,940 | 72.09% | 82.46% | 0.6175 | 0.6579 |

Evaluation covers 329 evidence-bearing development questions.
The held-out split was not used for configuration selection.

### Error Analysis

Combined dense and sparse candidate recall was 94.12%,
94.62%, and 94.32% for fixed, source-aware 75%, and
source-aware 50% chunking, respectively.

Across both source-aware comparisons, 27 of 28 top-five
recall regression instances retained or improved candidate
evidence coverage, indicating a ranking bottleneck.

Representative cases also showed directly relevant evidence
in source-aware chunks despite lower document rankings.
Generation quality was not evaluated in this experiment.

### Decision

Retain normalized fixed chunking for subsequent retrieval
optimization. Source-aware chunking remains a configurable
alternative.

Fixed chunking achieved higher top-five recall with fewer
indexed chunks. The candidate-to-ranking gap motivates
subsequent reranking evaluation.

### Reproducibility

- Configurations: configs/normalized.yaml,
  configs/source_aware.yaml, configs/source_aware_50.yaml
- Results: results/runs/source_aware_75_10000 and
  results/runs/source_aware_50_10000
- Error analysis: results/runs/chunking_error_analysis_10000
- Consolidated metrics: results/experiment_registry.csv

The 50% build reused an existing chunk artifact after an
interruption. Its reported build duration excludes the
interrupted attempt and is not directly comparable with
full-build durations.

## Metadata Experiment

### Representation

Document titles and source types are prepended to chunk text
before dense embedding and BM25 encoding. Metadata inclusion
is independently configurable for each retrieval branch.

The metadata prefix is limited to 64 tokens, with the combined
embedding input constrained to the model's 512-token limit.
Original chunk content and point identities remain unchanged.

### Experimental Setup

- 10,000 corpus records and 46,705 chunks.
- Normalized content, fixed 384-token chunks, 48-token overlap.
- Identical chunk artifact before and after enrichment.
- 350 development questions, including 329 with annotated evidence.
- 50 retrieval candidates per branch.
- RRF constant of 60.

All enriched inputs passed token-budget validation. The maximum
observed input length was 450 tokens.

### Standalone Retrieval

| Configuration | Recall@5 | MRR@5 | nDCG@10 | P95 latency (ms) |
|---|---:|---:|---:|---:|
| Normalized dense | 55.45% | 0.4755 | 0.5022 | 201.33 |
| Enriched dense | 64.37% | 0.5427 | 0.5580 | 197.06 |
| Normalized BM25 | 71.92% | 0.6459 | 0.6672 | 187.78 |
| Enriched BM25 | 74.88% | 0.6794 | 0.6950 | 184.27 |

Metadata improved Recall@5 by 8.92 percentage points for dense
retrieval and 2.96 percentage points for BM25.

Both enriched branches completed all 350 queries without
technical errors.

### Independent Enrichment

Weighted RRF with dense and BM25 weights of 0.25 and 0.75:

| Metadata inclusion | Recall@5 | Recall@10 | MRR@5 | nDCG@10 |
|---|---:|---:|---:|---:|
| Neither | 73.47% | 81.99% | 0.6326 | 0.6645 |
| Dense only | 74.10% | 82.69% | 0.6589 | 0.6852 |
| BM25 only | 75.84% | 83.29% | 0.6461 | 0.6789 |
| Both | 75.73% | 83.76% | 0.6799 | 0.7031 |

All four representation combinations were evaluated using
equal RRF and weighted RRF at 25:75 and 10:90.

Full enrichment with 10:90 fusion achieved the highest
Recall@5 (76.03%). Full enrichment with 25:75 fusion provided
stronger overall ranking and Recall@10.

### Selection

Retain title and source enrichment in both branches, with
25:75 weighted RRF as the working retrieval configuration.

Candidate union recall reached 94.32%, compared with 75.73%
Recall@5. This indicates remaining early-ranking limitations.

### Reproducibility

- Configuration: `configs/metadata.yaml`
- Representation comparison: `scripts/compare_representations.py`
- Standalone and fusion results: `results/runs/metadata_10000/`
- Independent comparison: `results/runs/metadata_comparison_10000/`
- Experiment registry: `results/experiment_registry.csv`

Results are measured on the development split of the custom
evidence-aware corpus. Hybrid comparisons use cached candidate
rankings and do not include live hybrid latency measurements.

### Weighted reciprocal rank fusion

| Dense:BM25 | Recall@5 | MRR@10 | NDCG@10 | Failure@10 |
|---|---:|---:|---:|---:|
| 100:0 | 64.37% | 54.70% | 55.80% | 25.53% |
| 0:100 | 74.88% | 68.53% | 69.50% | 13.98% |
| 50:50 | 71.38% | 66.56% | 68.15% | 12.77% |
| 25:75 (selected) | 75.73% | **68.76%** | **70.31%** | **11.25%** |
| 10:90 | 76.03% | 68.11% | 69.69% | 12.77% |

Each branch contributes `weight / (60 + rank)`; absent candidates contribute zero. 25:75 was selected for balanced evidence recall, ranking quality and failure rate.

## Reranking Experiment

### Experimental Setup

The metadata-enriched weighted RRF configuration was evaluated
with cross-encoder reranking at candidate depths of 20 and 50.

- Model: `cross-encoder/ms-marco-MiniLM-L-6-v2`
- Maximum pair length: 512 tokens
- Inference batch size: 32
- Development questions: 350
- Evidence-eligible questions: 329
- Query-document pairs scored: 17,500

The reranker jointly scores the query and metadata-enriched
chunk text. Query and content are prioritized within the
token budget, with metadata reduced when necessary.

Both reranking depths reuse scores from the same top-50
candidate pool. Candidates outside the reranked prefix retain
their original relative order.

### Results

| Configuration | Recall@5 | Recall@10 | MRR@5 | nDCG@10 | Complete Evidence@10 |
|---|---:|---:|---:|---:|---:|
| Weighted RRF | 75.73% | 83.76% | 0.6799 | 0.7031 | 79.03% |
| RRF + rerank 20 | 75.76% | 83.64% | 0.6885 | 0.7037 | 79.03% |
| RRF + rerank 50 | 74.59% | 82.29% | 0.6859 | 0.6959 | 76.90% |

Top-20 reranking improved Recall@5 by 0.03 percentage points,
while top-50 reranking reduced it by 1.14 percentage points.

Top-20 reranking improved 22 questions and degraded 25.
Top-50 reranking improved 26 questions and degraded 32.

### Scoring Latency

Measured on a Kaggle T4 GPU with 50 candidates per query:

| Percentile | Scoring latency |
|---|---:|
| P50 | 445.20 ms |
| P95 | 483.98 ms |
| P99 | 491.12 ms |

These measurements include pair preparation and cross-encoder
inference, but exclude live retrieval. Top-20 scoring latency
was not independently measured.

### Decision

Retain metadata-enriched weighted RRF without reranking.
The tested cross-encoder did not provide sufficient evidence
coverage improvement to justify an additional inference stage.

The reusable reranker and complete experimental results
are retained for reproducibility.

### Artifacts

- Configuration: `configs/reranking.yaml`
- Implementation: `src/enterprise_rag/retrieval/reranking.py`
- Evaluation: `scripts/evaluate_reranking.py`
- Results and scores: `results/runs/reranking_10000/`
- Experiment registry: `results/experiment_registry.csv`

Results are development-set measurements on the custom
evidence-aware corpus.

## Context Selection

### Experimental Setup

Three context selection strategies were evaluated using the
existing metadata-enriched weighted RRF candidate rankings:

- Ranked: select chunks in retrieval order.
- Unique document: retain one chunk per original document ID.
- Limited repetition: retain up to two chunks per document.

Both diversity-aware strategies exclude exact duplicate text.

The experiment used 350 development questions, including
329 with annotated evidence, and context budgets of five
and ten chunks. Content token budgets were 1,920 and 3,840,
excluding prompt formatting and metadata.

### Results

| Configuration | Context evidence recall | Complete evidence | Avg. unique documents | Avg. content tokens |
|---|---:|---:|---:|---:|
| Ranked 5 | 70.89% | 65.35% | 3.76 | 1863.26 |
| Unique document 5 | 75.73% | 69.91% | 5.00 | 1876.64 |
| Limited repetition 5 | 71.95% | 66.57% | 4.12 | 1870.17 |
| Ranked 10 | 79.95% | 74.16% | 7.08 | 3730.79 |
| Unique document 10 | 83.76% | 79.03% | 10.00 | 3760.43 |
| Limited repetition 10 | 81.62% | 76.60% | 7.99 | 3741.53 |

Unique-document selection improved context evidence recall
by 4.84 percentage points at five chunks and 3.81 percentage
points at ten chunks.

Compared with ranked selection, 28 and 27 questions improved
respectively, with no decreases in annotated document coverage.

### Decision

The initial retrieval-focused experiment selected unique-document
context selection. Subsequent generation optimization selected
limited repetition with up to 15 chunks and three per document.
Both selection strategies remain supported.

The existing retrieval metrics already deduplicate document
IDs. Context selection improves the document coverage of
the selected chunks rather than the underlying retrieval ranking.

Document-level coverage does not establish that the selected
chunk contains all required information. Answer correctness
and faithfulness require separate generation evaluation.

### Artifacts

- Implementation: `src/enterprise_rag/generation/context_builder.py`
- Evaluation: `scripts/evaluate_context_selection.py`
- Results: `results/runs/context_selection_10000/`
- Registry: `results/context_experiment_registry.csv`

### Expanded Context

The selected generation configuration uses a maximum of 15 chunks
and three chunks per document, preserving relevance order and
enforcing exact-text deduplication and the content token budget.

On 56 matched development optimization questions, correctness
improved from 67.86% to 79.46% and reference fact coverage
improved from 61.84% to 73.57%.

Mean selected context increased from 3,699 to 5,551 tokens.

See [generation evaluation](#generation-evaluation) for
evaluation scope and limitations.

## Final Retrieval

### Selected Configuration

The final retrieval configuration was selected using development-set
experiments and frozen before held-out evaluation.

- Normalized fixed chunking: 384 tokens with 48-token overlap.
- Metadata enrichment in both dense and sparse representations.
- BGE-small-en-v1.5 and BM25 retrieval.
- 50 candidates per branch.
- Weighted RRF: dense 0.25, sparse 0.75, k=60.
- No cross-encoder reranking.

The selected configuration is versioned in `configs/optimized.yaml`.

### Evaluation Protocol

The benchmark contains 350 development and 150 held-out questions,
with disjoint annotated evidence IDs.

Retrieval quality uses original document IDs after deduplication.
Questions without annotated evidence are excluded from evidence-based
quality metrics but included in execution and latency measurements.

Live evaluation uses warm models on a Kaggle Tesla T4 with Qdrant Cloud.
Hybrid retrieval executes both branches sequentially.

### Held-out Results

| Configuration | Recall@5 | Recall@10 | Recall@50 | MRR@5 | nDCG@10 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Vanilla dense | 62.12% | 67.77% | 80.82% | 0.5453 | 0.5563 |
| Standalone BM25 | 80.63% | 86.58% | 94.35% | 0.7534 | 0.7710 |
| Optimized hybrid | 83.12% | 89.20% | 95.06% | 0.7566 | 0.7875 |

Optimized hybrid retrieval improved Recall@5 by 21.00 percentage
points over vanilla dense and 2.48 points over standalone BM25.

### Latency

| Configuration | P50 | P95 | P99 |
| --- | ---: | ---: | ---: |
| Vanilla dense | 198.01 ms | 523.20 ms | 1165.06 ms |
| Standalone BM25 | 184.58 ms | 186.78 ms | 187.84 ms |
| Optimized hybrid | 377.50 ms | 381.97 ms | 389.40 ms |

The dense run exhibited elevated tail latency. Its cause was not
established. These measurements do not establish that hybrid retrieval
is inherently faster than dense retrieval.

### Ablation

| Configuration | Recall@5 | MRR@5 | nDCG@10 | Delta Recall@5 (pp) |
| --- | ---: | ---: | ---: | ---: |
| Selected hybrid | 75.73% | 0.6799 | 0.7031 | 0.00 |
| Without metadata | 73.47% | 0.6326 | 0.6645 | -2.26 |
| Without dense metadata | 75.84% | 0.6461 | 0.6789 | +0.11 |
| Without sparse metadata | 74.10% | 0.6589 | 0.6852 | -1.63 |
| Equal fusion weights | 71.38% | 0.6542 | 0.6815 | -4.35 |
| Without dense branch | 74.88% | 0.6794 | 0.6950 | -0.85 |
| Without sparse branch | 64.37% | 0.5427 | 0.5580 | -11.36 |

Ablation uses development-set experiments. The selected configuration
provides stronger overall ranking quality than sparse-only metadata,
despite its marginally lower Recall@5.

Normalization was evaluated separately because a raw-content,
metadata-enriched index was not constructed.

Cached fusion experiments do not provide live retrieval latency.
Missing latency values remain unreported.

### Limitations

The corpus is a custom evidence-aware subset, not the official
full-corpus benchmark. Development-question BM25 mining may influence
the retrieval distribution.

Document-level evidence coverage does not establish passage-level
sufficiency, answer correctness or faithfulness.

### Artifacts

- `results/retrieval_summary.csv`
- `results/ablation.csv`
- `results/final_evaluation.csv`
- `results/experiment_registry.csv`
- `results/runs/final_retrieval_10000/`

The complete candidate caches are retained separately from the
repository. Run manifests contain their SHA256 fingerprints.

## Generation Evaluation

### Per-run generation aggregates

| Configuration | Judged | Correctness | Faithfulness | Citation support | Citation validity | Appropriate abstention | P50 E2E |
|---|---:|---:|---:|---:|---:|---:|---:|
| Dense baseline | 35 | 44.29% | 90.58% | 95.65% | 100% | 88.57% | 3.87 s |
| Hybrid retrieval | 30 | 63.33% | 97.42% | 100% | 100% | 96.67% | 3.72 s |
| + Completeness prompt | 65 | 68.46% | 96.36% | 100% | 100% | 95.38% | 4.48 s |
| + 15-chunk context (selected) | 56 | **79.46%** | **98.91%** | 99.04% | 100% | 98.21% | 4.41 s |
| + Reranked augmentation | 54 | 82.41% | 97.53% | 99.02% | 100% | 100% | 4.91 s |
| + Higher reasoning (vs. 15 chunks) | 48 | 82.29% | 97.30% | 98.40% | 100% | 97.92% | 7.44 s |

These are per-run aggregates on different successfully judged subsets; controlled paired comparisons and selection decisions are in [Generation evaluation](#generation-evaluation). Higher reasoning and reranked augmentation were not selected.

**Extended evaluation:** 150 test-partition questions attempted, 99 valid judgments (66% coverage): 75.76% correctness, 96.45% faithfulness, 97.66% citation support, 100% citation validity and 97.98% appropriate abstention. Automated quality scores exclude unjudged cases.

Citation validity checks that source IDs exist; citation support measures whether cited evidence supports the claim. No separate citation-accuracy metric was computed.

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


### Methodology

- 45 randomly sampled held-out questions, seed 42.
- 90 planned evaluations across dense baseline and optimized hybrid modes.
- GPT-OSS-120B generator and DeepSeek V4.1 Flash automated judge.
- Maximum 10 context chunks per configuration.
- Identical generation settings and evaluation rubric.
- Retrieval configurations frozen before held-out evaluation.

The judge assesses answer correctness, reference fact coverage,
faithfulness, citation support and appropriate abstention.
Correctness uses scores of 0, 0.5 and 1.

### Matched-pair results

| Metric | Baseline | Optimized | Applicable pairs |
| --- | ---: | ---: | ---: |
| Mean correctness | 46.15% | 63.46% | 26 |
| Reference fact coverage | 46.79% | 60.26% | 26 |
| Fully correct rate | 30.77% | 53.85% | 26 |
| Faithfulness | 97.73% | 98.89% | 15 |
| Citation support | 100% | 100% | 15 |
| Citation validity | 100% | 100% | 26 |
| Appropriate abstention | 92.31% | 100% | 26 |
| Abstention rate | 30.77% | 30.77% | 26 |

Mean correctness improved by 17.31 percentage points.
Fully correct answers increased from 8 to 14 among the 26
matched questions.

Faithfulness and citation support exclude cases where the
metric is not applicable to both answers.

### All completed judgments

| Metric | Baseline | Optimized |
| --- | ---: | ---: |
| Evaluated questions | 35 | 30 |
| Mean correctness | 44.29% | 63.33% |
| Reference fact coverage | 44.76% | 58.00% |
| Fully correct rate | 31.43% | 50.00% |
| Faithfulness | 90.58% | 97.42% |
| P50 end-to-end latency | 3.87 s | 3.72 s |
| P95 end-to-end latency | 8.03 s | 8.31 s |

These aggregates use different successfully evaluated question
sets and should not be interpreted as a controlled paired comparison.

### Execution reliability

| Outcome | Baseline | Optimized |
| --- | ---: | ---: |
| Attempted | 45 | 45 |
| Successful generations | 38 | 33 |
| Completed judgments | 35 | 30 |
| Generation success rate | 84.44% | 73.33% |
| Evaluation completion rate | 77.78% | 66.67% |
| Provider safety blocks | 7 | 12 |
| Judge output truncations | 3 | 3 |

Of the 45 sampled questions, 26 had completed judgments for both
configurations, nine for baseline only, four for optimized only,
and six for neither.

Failed requests were recorded rather than replaced or retried.
The optimized configuration had lower execution reliability
despite stronger conditional answer-quality scores.

### Interpretation and limitations

Matched-pair analysis controls for differences in evaluated
question identities but cannot eliminate missingness bias.

The results are automated LLM-judge estimates, not independent
human annotations. Citation validity checks source identifiers;
citation support assesses whether cited evidence supports claims.

Six generated answers lacked valid automated judgments because
the judge reached its output limit. They remain unevaluated
in the formal quality aggregates.

The benchmark uses a custom evidence-aware corpus subset,
not the official full-corpus leaderboard.

### Cost

Conservative benchmark list-price accounting: $0.29729336,
including outstanding request reservations.

This is not the actual provider-billed amount.

### Reproducibility artifacts

- [Run manifest](results/runs/final_generation_45/run_manifest.json)
- [Aggregate metrics](results/runs/final_generation_45/generation_summary.csv)
- [Per-question scores](results/runs/final_generation_45/per_question.csv)
- [Matched-pair summary](results/runs/final_generation_45/matched_pair_summary.csv)
- [Matched-pair records](results/runs/final_generation_45/matched_pair_per_question.csv)
- [Execution status](results/runs/final_generation_45/execution_status.csv)
- [Execution reliability](results/runs/final_generation_45/execution_reliability.csv)

### Subsequent Prompt Evaluation

The remaining 105 questions from the original test partition
were used to compare the original prompt against a revised
completeness-oriented prompt, with hybrid retrieval and
a ten-chunk context budget.

| Metric | Original prompt | Revised prompt |
| --- | ---: | ---: |
| Mean correctness | 66.67% | 69.17% |
| Reference fact coverage | 58.41% | 61.61% |
| Faithfulness | 95.33% | 96.22% |
| Citation support | 100% | 100% |
| Appropriate abstention | 96.67% | 95.00% |

There were 60 matched evaluations, including 52 jointly
applicable faithfulness and citation-support pairs.
The original prompt completed 68 of 105 evaluations,
and the revised prompt completed 65 of 105.

The revised prompt was selected for subsequent development.

### Expanded Evidence Context

Expanded context was evaluated on the 65 successfully judged revised-prompt questions (56 matched completed pairs). See evaluation scope.

The revised prompt was retained while context selection changed
from ten distinct-document chunks to 15 chunks with a maximum
of three per document.

| Metric | Previous context | Expanded context | Pairs |
| --- | ---: | ---: | ---: |
| Mean correctness | 67.86% | 79.46% | 56 |
| Reference fact coverage | 61.84% | 73.57% | 56 |
| Faithfulness | 96.02% | 98.82% | 48 |
| Citation support | 100% | 98.96% | 48 |
| Citation validity | 100% | 100% | 56 |
| Appropriate abstention | 94.64% | 98.21% | 56 |

Of 65 attempted expanded-context evaluations, 56 completed.
Four generation failures and five invalid judgments prevented
evaluation of the remaining nine questions.

Across all 56 completed evaluations:

| Metric | Expanded context |
| --- | ---: |
| Mean correctness | 79.46% |
| Fully correct answers | 69.64% |
| Reference fact coverage | 73.57% |
| Faithfulness | 98.91% |
| Citation support | 99.04% |
| Citation validity | 100% |
| Appropriate abstention | 98.21% |
| Median end-to-end latency | 4.41 s |
| P95 end-to-end latency | 7.48 s |

Faithfulness and citation support each use 52 applicable answers.

### Additional Optimization Experiments

| Comparison | Matched questions | Expanded context | Candidate |
| --- | ---: | ---: | ---: |
| Reranked augmentation | 54 | 79.63% | 82.41% |
| High reasoning | 48 | 84.38% | 82.29% |

Reranked augmentation improved conditional correctness but
reduced faithfulness and introduced additional CPU inference
overhead. It was not selected.

High reasoning increased the reasoning effort and completion
token limit together. It reduced matched correctness and
increased mean end-to-end latency from 4.67 to 8.57 seconds.
It was not selected.

Answer refinement was stopped after 28 of 56 planned questions.
All 28 attempted evaluations completed, with mean correctness
of 73.21%. Refinement was not selected.

The selected configuration retains the revised prompt, expanded
context, default reasoning effort and weighted hybrid retrieval
without reranking or answer refinement.

### Complete generation decision ledger

Each row compares its own matched question cohort. Values are percentage scores; latency is mean end-to-end when available. Faithfulness uses jointly applicable cases and may have a smaller denominator than correctness. A dash denotes an unreported value in this summary.

| Experiment | Pairs | Correctness before → after | Fact coverage before → after | Faithfulness before → after | Mean E2E before → after | Decision |
|---|---:|---:|---:|---:|---:|---|
| Dense → hybrid | 26 | 46.15 → 63.46 | 46.79 → 60.26 | 97.73 → 98.89 | — | Selected; improved grounded answers |
| Prompt development pilot | 19 | 86.84 → 92.11 | 74.07 → 83.77 | 94.05 → 97.04 | — | Selected for broader comparison |
| Completeness prompt | 60 | 66.67 → 69.17 | 58.41 → 61.61 | 95.33 → 96.22 | 5.29 → 5.52 s | Selected |
| Context 10 → 15 chunks | 56 | 67.86 → 79.46 | 61.84 → 73.57 | 96.02 → 98.82 | 5.56 → 4.78 s | Selected |
| Reranked augmentation | 54 | 79.63 → 82.41 | 74.55 → 74.55 | 98.84 → 97.42 | 4.73 → 5.12 s | Rejected; reduced grounding, extra inference |
| Higher reasoning | 48 | 84.38 → 82.29 | 77.62 → 79.49 | 98.79 → 97.30 | 4.67 → 8.57 s | Rejected; lower quality, more latency |
| Answer refinement | 28 | 78.57 → 73.21 | 75.89 → 67.56 | 100 → 98.08 | 4.60 → 7.75 s | Stopped; lower quality |
| Question-aware selector + prompt | 52 | 80.77 → 78.85 | 74.84 → 72.28 | 99.17 → 98.09 | 4.70 → 5.00 s | Rejected |
| Additional prompt-only revision | 22 | 52.27 → 45.45 | 36.77 → 40.94 | 97.89 → 90.79 | 4.94 → 6.21 s | Rejected |
| Depth 100, cap 1 | 19 | 97.37 → 89.47 | 92.98 → 82.25 | 98.72 → 98.25 | — | Rejected on development |

Additional matched reliability metrics (percent); citation validity was 100% on both sides of each listed comparison.

| Experiment | Citation support before → after | Appropriate abstention before → after |
|---|---:|---:|
| Dense → hybrid | 100 → 100 | 92.31 → 100 |
| Completeness prompt | 100 → 100 | 96.67 → 95.00 |
| Context expansion | 100 → 98.96 | 94.64 → 98.21 |
| Reranked augmentation | 98.98 → 98.98 | 98.15 → 100 |
| Higher reasoning | 98.94 → 98.40 | 97.92 → 97.92 |
| Answer refinement | 98.08 → 100 | 96.43 → 92.86 |
| Question-aware selector + prompt | 98.94 → 97.87 | 98.08 → 100 |
| Additional prompt-only revision | 100 → 94.74 | 95.45 → 95.45 |
| Depth 100, cap 1 | 97.37 → 97.37 | 100 → 100 |

The 24-question prompt-only experiment targeted underperforming items; its results cannot represent the full partition. Complete matched calculations are retained in the generation experiment archives. The selected configuration is the revised completeness prompt with 15 chunks and cap 3, depth 50, default reasoning, without reranking.

### Extended execution reliability

97 valid judgments were available before judgment recovery. Failure classification for the other 53 was: 42 provider safety blocks, 3 generation truncations, 1 invalid inline citation and 7 judge truncations. Recovery of saved answers added 2 valid judgments (both partially correct); the remaining 51 comprise 42 provider blocks, 4 other generation failures and 5 unresolved judgment truncations. No successful outputs were replaced with better-scoring alternatives.

Final coverage is 99/150 (66%). Correctness is 75.76% on these 99 judgments, with 64 fully correct, 22 partially correct and 13 incorrect. Faithfulness and citation support are computed on applicable answers only. Citation validity is a structural check; support is an automated claim-evidence assessment, not a separately measured citation-accuracy metric.

### Question-type snapshot (before judgment recovery)

| Question type | Test | Judged | Correctness | Fact coverage | Faithfulness | Citation support |
|---|---:|---:|---:|---:|---:|---:|
| Basic | 52 | 41 | 86.59% | 83.94% | 99.11% | 98.78% |
| Completeness | 6 | 3 | 66.67% | 41.67% | 66.67% | 83.33% |
| Conflicting info | 6 | 4 | 100% | 100% | 100% | 100% |
| Constrained | 9 | 5 | 60% | 83.52% | 100% | 100% |
| High level | 3 | 3 | 33.33% | 24.44% | 100% | 93.33% |
| Info not found | 6 | 4 | 100% | 100% | 100% | 100% |
| Intra-document reasoning | 12 | 10 | 95% | 91.67% | 100% | 100% |
| Miscellaneous | 6 | 5 | 100% | 80% | 100% | 100% |
| Project related | 12 | 2 | 50% | 41.67% | 75% | 75% |
| Semantic | 38 | 20 | 45% | 40.17% | 93.16% | 96.88% |

These 97 observations precede the two recovery judgments. The conflicting-info slice is promising but incomplete; no dedicated supersession engine or separate conflict detection rate was measured. Semantic and multi-document completeness remain priorities.

### Final Evaluation Scope

The original retrieval evaluation remains independent of the
subsequent generation optimization.

Generation comparisons use automated judgments and conditional
matched subsets. Different comparison subsets must not be
treated as directly comparable overall scores.

The 84.38% correctness result applies specifically to the
48-question matched reasoning comparison. The overall completed
expanded-context correctness score is 79.46%.

The extended evaluation attempted all 150 original test questions; 99 have valid judgments. See the evaluation scope above.

### Optimization Artifacts

Original aggregate and matched comparison CSV files are
available in [generation optimization results](results/runs/generation_optimization/).


### Final configuration validation

See [final configuration validation](#final-configuration-validation) for the paired development comparison and extended benchmark coverage.

## Retrieval Depth Optimization

### Experimental setup

The existing hybrid retrieval system was evaluated with candidate
depths of 50 and 100, document caps of 1 to 3, and cross-encoder
rank fusion. The embedding model, BM25 configuration, index,
chunking strategy and generation model were unchanged.

Configuration exploration used 350 development questions.
Comparison on the original 150-question test partition uses 141 evidence-eligible questions. The offline candidates are not the deployed configuration; see evaluation scope.

### Retrieval comparison

All ranking metrics below are percentages.

| Metric | production | lightweight_50 | lightweight_100 | optimized |
|---|---:|---:|---:|---:|
| recall_at_5 | 83.117 | 83.117 | 83.826 | 85.386 |
| recall_at_10 | 89.204 | 89.204 | 89.677 | 90.922 |
| recall_at_50 | 95.063 | 95.063 | 95.319 | 96.028 |
| mrr_at_5 | 75.662 | 75.662 | 74.740 | 79.693 |
| mrr_at_10 | 76.190 | 76.190 | 75.242 | 80.143 |
| ndcg_at_10 | 78.747 | 78.747 | 78.096 | 81.677 |
| precision_at_5 | 23.546 | 23.546 | 23.688 | 24.113 |
| hit_rate_at_10 | 90.071 | 90.071 | 90.780 | 92.908 |
| complete_evidence_rate_at_10 | 86.525 | 86.525 | 87.234 | 87.943 |
| retrieval_failure_rate_at_10 | 9.929 | 9.929 | 9.220 | 7.092 |

### Context comparison

Recall, completeness and pool recall are percentages.
Gains are percentage points. Document and token counts are means
over the 141 eligible questions.

| Metric | production | lightweight_50 | lightweight_100 | optimized |
|---|---:|---:|---:|---:|
| pool_recall | 96.659 | 96.659 | 97.589 | 97.589 |
| context_recall | 91.474 | 91.769 | 92.478 | 91.710 |
| complete_evidence | 88.652 | 89.362 | 90.071 | 90.071 |
| unique_docs | 11.489 | 15.000 | 15.000 | 15.000 |
| context_tokens | 5553.823 | 5586.730 | 5590.369 | 5591.872 |
| context_gain_pp | 0.000 | 0.296 | 1.005 | 0.236 |
| complete_gain_pp | 0.000 | 0.709 | 1.418 | 1.418 |
| improved | 0.000 | 2.000 | 3.000 | 3.000 |
| regressed | 0.000 | 0.000 | 0.000 | 1.000 |
| unchanged | 141.000 | 139.000 | 138.000 | 137.000 |

### Development results

| Configuration | Context recall (%) | Complete evidence (%) |
|---|---:|---:|
| Production | 84.201 | 79.027 |
| Depth 50, document cap 1 | 88.037 | 84.195 |
| Depth 100, document cap 1 | 88.142 | 84.195 |
| Depth 100, weighted reranking, document cap 1 | 89.319 | 85.106 |

### Cross-encoder configuration

- Model: cross-encoder/ms-marco-MiniLM-L-6-v2
- Candidate depth: 100 per retrieval branch
- Hybrid rank weight: 0.75
- Semantic rank weight: 0.25
- Reciprocal rank fusion constant: 60
- Context limit: 15 chunks
- Maximum chunks per document: 1
- Context token budget: 5760

### CPU performance

The cross-encoder was benchmarked locally on 10 seeded development
questions using cached retrieval candidates.

| Metric | Result |
|---|---:|
| Mean candidates | 180.9 |
| Model loading | 31.23 s |
| Mean reranking and selection | 31.45 s |
| P50 | 29.99 s |
| P95 | 39.44 s |
| Maximum | 40.86 s |
| Peak process RSS | 1113.34 MiB |


This benchmark excludes live retrieval, resident embedding models,
LLM inference and deployment hardware. It measures local
reranking overhead rather than end-to-end application latency.

### Experimental conclusions

Weighted cross-encoder rank fusion improved all ten reported
retrieval ranking metrics relative to production.

The lightweight depth-100 configuration with a one-chunk document
cap achieved 92.478% context recall and 90.071% complete evidence,
with three improved questions and zero context-recall regressions
among the 141 eligible questions.

The lightweight configuration avoids additional model inference,
although three ranking metrics declined relative to production.

A one-chunk document cap improves document diversity but can omit
complementary passages from the same document. Document-level
recall does not establish answer completeness or correctness.

These results describe offline retrieval and context experiments,
not a change to the deployed generation pipeline.

### Reproducibility artifacts

See `results/runs/retrieval_depth_optimization/` for comparison
tables, paired context results, the original experiment manifest
and the CPU benchmark. The original manifest describes the full
evaluation archive, not only the published summary files.

## Final Configuration Validation

### Objective

Evaluate whether increased retrieval depth and document diversity
improve generated-answer quality without additional inference models.

### Configuration

| Parameter | Control | Candidate |
| --- | ---: | ---: |
| Retrieval depth | 50 | 100 |
| Maximum chunks per document | 3 | 1 |
| Maximum context chunks | 15 | 15 |
| Context token budget | 5760 | 5760 |

Generator, judge, prompt, index and fusion weights were unchanged.

### Development evaluation

Both configurations attempted the same 30 development questions.
The control completed 22 judgments and the candidate completed 19.
There were 19 matched judgments.

| Metric | Matched | Control | Candidate | Change (pp) |
| --- | ---: | ---: | ---: | ---: |
| correctness | 19 | 97.37% | 89.47% | -7.89 |
| fact_coverage | 19 | 92.98% | 82.25% | -10.73 |
| fully_correct_rate | 19 | 94.74% | 78.95% | -15.79 |
| faithfulness | 19 | 98.72% | 98.25% | -0.47 |
| citation_support | 19 | 97.37% | 97.37% | +0.00 |
| citation_valid | 19 | 100.00% | 100.00% | +0.00 |
| appropriate_abstention | 19 | 100.00% | 100.00% | +0.00 |

### Decision

The candidate was rejected. Three fully correct control answers
became partially correct, with no correctness improvements among
matched questions.

Greater document diversity may remove complementary passages from
the same document, but this mechanism was not independently verified.

The deployed configuration remains unchanged.

### Extended benchmark coverage

A separate evaluation of the retained production configuration
attempted all 150 questions in the original test partition.

| Metric | Result |
| --- | ---: |
| Successfully judged | 99/150 |
| Correctness | 75.76% |
| Reference fact coverage | 72.62% |
| Fully correct answers | 64.65% |
| Faithfulness | 96.45% |
| Citation support | 97.66% |
| Citation validity | 100% |
| Appropriate abstention | 97.98% |

The remaining 51 questions lack valid judgments. These results
describe successful evaluations rather than complete test-set quality.

See the evaluation scope at the start of this document.

### Artifacts

- [Matched summary](results/runs/final_configuration_validation/matched_summary.csv)
- [Per-question comparison](results/runs/final_configuration_validation/matched_per_question.csv)
- [Control summary](results/runs/final_configuration_validation/dev_control/generation_summary.csv)
- [Candidate summary](results/runs/final_configuration_validation/dev_candidate/generation_summary.csv)
- [Retrieval experiments](#retrieval-depth-optimization)

## Deployment

### Deployment Overview

The application is deployed publicly on Hugging Face Spaces.

- Application: Gradio
- Hosting: Hugging Face ZeroGPU with CPU-first inference
- Vector storage: Qdrant Cloud
- Generation: GPT-OSS-120B through Qubrid
- Source control and CI: GitHub and GitHub Actions

[Live application](https://huggingface.co/spaces/ashwini786/enterprise-rag-system)

### System Components

| Component | Responsibility |
| --- | --- |
| ingestion | Corpus preparation, normalization and token-aware chunking |
| indexing | Dense and sparse representations and Qdrant indexing |
| retrieval | Dense search, BM25 search and weighted rank fusion |
| generation | Context selection, prompting and response validation |
| evaluation | Retrieval metrics and evaluation utilities |
| pipeline.py | End-to-end retrieval and generation orchestration |
| app.py | Interactive application and request handling |

The application imports the same core package used by the evaluation
scripts. Retrieval and generation logic are not duplicated in the UI.

### Request Flow

1. Validate the question, retrieval mode and optional source filters.
2. Check the application request allowance.
3. Encode the query and retrieve candidate chunks from Qdrant.
4. Apply weighted rank fusion in optimized hybrid mode.
5. Select up to 15 context chunks, with at most three per document
   and a 5,760-token content budget.
6. Submit the question and selected evidence to the generation model.
7. Validate the structured response and citation identifiers.
8. Display the answer, source excerpts, retrieval results and metrics.

The dense baseline uses the raw-content index. The optimized mode
uses normalized content, title and source metadata, and weighted
dense-BM25 retrieval.

Both modes share the generation pipeline and context-selection policy.

### Generation and Evidence

The generation model receives the question and selected source
excerpts with request-local citation identifiers.

The prompt instructs the model to answer using the supplied evidence,
treat document content as untrusted data, and abstain when evidence
is insufficient.

Structured response validation checks answer fields, abstention
consistency and citation identifiers.

Citation identifiers are mapped back to retrieved document excerpts.
Identifier validation does not independently establish factual
correctness or citation entailment.

### Local Execution

The local development environment uses Python 3.11 and uv.

Install the application and embedding dependencies:

    uv sync --locked --extra app --extra embeddings

Configure the following environment variables:

| Variable | Purpose |
| --- | --- |
| QDRANT_URL | Qdrant Cloud endpoint |
| QDRANT_API_KEY | Access to configured collections |
| QUBRID_API_KEY | Hosted generation access |

The configured Qdrant collections must already exist. To use a
different Qdrant instance, construct the required indexes and update
the collection configuration in configs/generation.yaml.

Launch:

    uv run --locked python app.py

### Hugging Face Deployment

The hosted application uses the Gradio SDK with Python 3.12.12
and ZeroGPU hardware.

Deployment files include:

- app.py
- src/enterprise_rag/
- configs/generation.yaml
- configs/optimized.yaml
- results/final_evaluation.csv
- results/runs/final_generation_45/matched_pair_summary.csv
- results/runs/generation_optimization/context_comparison.csv
- requirements.txt
- LICENSE
- Space README.md containing hosting configuration

The Space requirements.txt is populated from the repository's
requirements-zerogpu.txt.

The repository maintains separate dependency specifications for
local development, CPU deployment and ZeroGPU compatibility.

The hosted runtime imports the package directly from src rather
than installing the local Python 3.11 package distribution.

#### Space secrets

- QDRANT_URL
- QDRANT_API_KEY
- QUBRID_API_KEY

#### Space variables

| Variable | Value |
| --- | --- |
| PYTHONPATH | src |
| ENABLE_ZEROGPU | true |
| EMBEDDING_DEVICE | cpu |
| USE_GPU_EMBEDDING | false |
| DEMO_DAILY_LIMIT | 50 |
| GRADIO_ANALYTICS_ENABLED | False |

#### Query embedding execution

Dense query embedding runs on the hosted CPU by default, without requesting GPU allocation.

Optional GPU execution is available through USE_GPU_EMBEDDING=true.
If ZeroGPU quota is exhausted, the application automatically falls back to CPU inference using the same embedding model.

Both automatic CPU fallback and consecutive CPU-first requests were verified in the public deployment.

Sparse encoding, retrieval orchestration, response validation
and UI processing do not require a dedicated GPU.

Qdrant search and LLM inference are provided by external services.
Corpus indexing is performed separately from application startup.

### Operational Controls

- Server-side credentials are not exposed through the application.
- Deployment database credentials have read-only access to the
  required collections.
- Hosted inference uses a restricted API key.
- Question length and source-filter values are validated.
- The application uses a bounded request queue.
- Public inference requests are processed with concurrency limited
  to one.
- A process-local daily request counter limits demo usage.
- Failed requests clear previous answers, evidence and metrics.
- Provider rejection, rate limiting and connection failures return
  user-facing status messages.

The daily request counter resets on process restart. Provider-side
limits provide an additional layer of usage control.

### Observability

The application displays:

- Retrieval latency
- Generation latency
- End-to-end latency
- Selected context size and content token count
- API input and output token usage
- Estimated list-price inference cost

Estimated cost is calculated from configured model prices and
reported token usage. It is not a measurement of actual billing.

Application logs include request performance metrics and failure
categories without logging question text.

### Verification

The deployed application has been verified for:

- Public access without Hugging Face authentication.
- Dense baseline and optimized hybrid inference.
- Answer generation and citation display.
- Retrieval inspection and live metrics.
- Clearing previous answer and metrics after invalid input.

Local verification includes simulated provider rejection,
input validation, request-limit handling, lint checks and the
automated project test suite.

### Limitations

Hosted latency includes infrastructure and external service
overhead. It is not directly comparable to
warm-model retrieval benchmark latency.

The application depends on external service availability,
provider safety filtering and configured usage limits.

Retrieval quality has been evaluated on a held-out benchmark
partition. Generation quality has been measured using automated
judgments, with incomplete evaluation coverage. See the evaluation scope and final configuration validation for generation selection and coverage.

See [generation evaluation](#generation-evaluation).

## Repository

| Path | Purpose |
|---|---|
| `src/enterprise_rag/` | Core ingestion, indexing, retrieval, generation and evaluation |
| `app.py` | Interactive Gradio application |
| `configs/` | Versioned pipeline settings |
| `scripts/`, `notebooks/` | Reproduction workflows |
| `tests/` | Regression tests |
| [Detailed evaluation methodology](#evaluation-methodology) | Full experimental protocols and reproducibility instructions |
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

Corpus preparation and indexing reproduction instructions are in the [evaluation methodology](#evaluation-methodology).

## Future work

- Improve paraphrased-query retrieval with adaptive fusion, query rewriting and parent-document or late chunking. Title/source metadata enrichment is already implemented.
- Improve multi-document completeness with evidence-aware selection and hierarchical synthesis.
- Validate conflict resolution using explicit supersession signals when chronology or authority is established.
- Extend evaluation coverage and validate candidate improvements on a fresh independent benchmark.

## License

[MIT](LICENSE)
