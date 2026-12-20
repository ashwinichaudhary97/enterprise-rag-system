# Corpus Analysis

## Dataset

The analysis uses the documents and questions from
[EnterpriseRAG-Bench](https://huggingface.co/datasets/onyx-dot-app/EnterpriseRAG-Bench).

- Dataset revision: `69916e31c68aa5963c00248fd7f0bc12d04fd235`
- Declared dataset license: MIT
- Both source Parquet files were verified against their published SHA-256 hashes.
- The complete corpus was analyzed on Kaggle using batched Parquet reads.

## Corpus quality

| Metric | Count |
| --- | ---: |
| Raw records | 511,962 |
| Nonempty records | 511,961 |
| Unique original document IDs | 511,957 |
| Enterprise sources | 9 |
| Empty content records | 1 |
| Conflicting document IDs | 4 |

Four original document IDs identify pairs of distinct records.
One of these IDs is referenced by the benchmark evidence annotations.
Discarding conflicting records solely by original ID could remove useful
information.

The initial unique-ID analysis retained the first valid record per ID.
The subsequent token analysis included all nonempty records.

## Benchmark evidence coverage

The benchmark contains 500 questions, of which 470 have annotated
supporting document IDs.

All 722 required original document IDs were found in the full corpus.
These correspond to 723 records when both versions of the conflicting
evidence ID are retained.

The remaining 30 questions have no annotated supporting document IDs.
This does not establish that they are unanswerable.

The benchmark split contains 350 development questions and 150 held-out
test questions, with no shared question IDs or annotated evidence IDs.

## Source distribution

Slack and Gmail account for approximately 79.5% of the unique-ID corpus.

Confluence and Jira account for approximately 2.2% of the corpus but
contain approximately 46% of the annotated supporting document IDs
in the initial unique-ID analysis.

This imbalance makes unrestricted random corpus sampling unsuitable
for reliably preserving benchmark evidence.

## Content serialization

The corpus contains ordinary multiline text, escaped newline sequences,
serialized email threads, technical documentation, structured issue
descriptions and conversation transcripts.

Approximately 95.52% of Gmail records contain escaped newlines without
actual newline characters. Only 16.41% of Gmail records were successfully
identified as JSON lists of strings.

JSON parsing failures do not necessarily indicate corrupted content.

Triple-backtick markers occur in approximately 73.24% of Slack records.
Technical formatting should therefore not be treated as disposable noise.

## Token analysis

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

## Indexing resource estimates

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

## Limitations

- Evidence coverage is measured using original document IDs.
- One annotated evidence ID refers to conflicting records.
- Representative document inspection used small samples per source.
- Normalization was exploratory rather than a validated production policy.
- Content and metadata token counts were measured separately.
- Chunk counts are estimates rather than actual indexed chunk counts.
- Subset storage estimates use average full-corpus chunk counts.
- No retrieval or answer generation performance was measured in this analysis.

## Reproduction

The analysis notebook is available at
[`notebooks/01_corpus_analysis.ipynb`](../notebooks/01_corpus_analysis.ipynb).

Aggregate results and dataset provenance are available in
[`results/eda/`](../results/eda/).

Detailed per-record statistics are retained separately from the Git
repository.
