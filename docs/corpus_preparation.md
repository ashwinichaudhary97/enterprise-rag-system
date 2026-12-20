# Corpus Preparation

## Overview

The initial retrieval corpus contains 10,000 records selected from
Onyx EnterpriseRAG-Bench. The preparation pipeline preserves all
annotated evidence while including related documents and randomly
sampled background records.

The implementation uses batched Parquet ingestion, deterministic
record identities, conservative email normalization, and SQLite FTS5
for full-corpus lexical candidate mining.

## Corpus Construction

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

## Full-Corpus Processing

| Metric | Count |
| --- | ---: |
| Scanned records | 511,962 |
| Indexed records | 511,961 |
| Invalid records | 1 |
| Duplicate record identities | 0 |
| Unique original document IDs | 511,957 |
| Conflicting document IDs | 4 |

Conflicting document versions are preserved using deterministic record
identities while retaining their original document IDs.

## Selected Corpus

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

## Evidence Coverage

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

## Normalization

Original content is preserved alongside normalized content.
Normalization is restricted to recognized serialized email lists.

| Method | Full corpus | Selected corpus |
| --- | ---: | ---: |
| Unchanged | 431,955 | 8,771 |
| JSON email list | 18,522 | 252 |
| Python email list | 61,484 | 977 |

Normalization affected 12.29% of selected records. Its effect on
retrieval quality has not yet been established.

## Execution Performance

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

## Reproducibility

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

- [Preparation script](../scripts/prepare_dataset.py)
- [Preparation notebook](../notebooks/02_corpus_preparation.ipynb)
- [Configuration](../configs/default.yaml)
- [Dataset provenance](../results/eda/dataset_provenance.json)
- [Benchmark split](../data/manifests/benchmark_split.json)
- [Corpus manifest](../data/manifests/corpus_10000_manifest.json)
- [Selected record manifest](../data/manifests/corpus_10000_records.csv)
- [Full-corpus analysis](corpus_analysis.md)

The selected corpus is stored separately from the Git repository.

## Limitations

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
