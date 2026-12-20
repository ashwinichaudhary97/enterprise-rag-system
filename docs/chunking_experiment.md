# Source-Aware Chunking Experiment

## Method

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

## Results

Weighted RRF with dense/sparse weights of 0.25/0.75:

| Strategy | Chunks | Recall@5 | Recall@10 | MRR@5 | nDCG@10 |
|---|---:|---:|---:|---:|---:|
| Normalized fixed | 46,705 | 73.47% | 81.99% | 0.6326 | 0.6645 |
| Source-aware 75% | 49,206 | 71.72% | 81.92% | 0.6265 | 0.6626 |
| Source-aware 50% | 51,940 | 72.09% | 82.46% | 0.6175 | 0.6579 |

Evaluation covers 329 evidence-bearing development questions.
The held-out split was not used for configuration selection.

## Error Analysis

Combined dense and sparse candidate recall was 94.12%,
94.62%, and 94.32% for fixed, source-aware 75%, and
source-aware 50% chunking, respectively.

Across both source-aware comparisons, 27 of 28 top-five
recall regression instances retained or improved candidate
evidence coverage, indicating a ranking bottleneck.

Representative cases also showed directly relevant evidence
in source-aware chunks despite lower document rankings.
Generation quality was not evaluated in this experiment.

## Decision

Retain normalized fixed chunking for subsequent retrieval
optimization. Source-aware chunking remains a configurable
alternative.

Fixed chunking achieved higher top-five recall with fewer
indexed chunks. The candidate-to-ranking gap motivates
subsequent reranking evaluation.

## Reproducibility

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
