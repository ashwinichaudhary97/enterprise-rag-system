# Retrieval depth and context optimization

## Experimental setup

The existing hybrid retrieval system was evaluated with candidate
depths of 50 and 100, document caps of 1 to 3, and cross-encoder
rank fusion. The embedding model, BM25 configuration, index,
chunking strategy and generation model were unchanged.

Configuration exploration used 350 development questions.
The original 150-question test partition was subsequently reused
for comparison, with 141 questions eligible for document-level
metrics. Final configuration selection used these comparisons,
so the selected configuration has no fresh independent test result.

## Retrieval comparison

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

## Context comparison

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

## Development results

| Configuration | Context recall (%) | Complete evidence (%) |
|---|---:|---:|
| Production | 84.201 | 79.027 |
| Depth 50, document cap 1 | 88.037 | 84.195 |
| Depth 100, document cap 1 | 88.142 | 84.195 |
| Depth 100, weighted reranking, document cap 1 | 89.319 | 85.106 |

## Cross-encoder configuration

- Model: cross-encoder/ms-marco-MiniLM-L-6-v2
- Candidate depth: 100 per retrieval branch
- Hybrid rank weight: 0.75
- Semantic rank weight: 0.25
- Reciprocal rank fusion constant: 60
- Context limit: 15 chunks
- Maximum chunks per document: 1
- Context token budget: 5760

## CPU performance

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

## Experimental conclusions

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

## Reproducibility artifacts

See `results/runs/retrieval_depth_optimization/` for comparison
tables, paired context results, the original experiment manifest
and the CPU benchmark. The original manifest describes the full
evaluation archive, not only the published summary files.
