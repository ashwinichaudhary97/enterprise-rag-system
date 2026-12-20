# Final Retrieval Evaluation

## Selected Configuration

The final retrieval configuration was selected using development-set
experiments and frozen before held-out evaluation.

- Normalized fixed chunking: 384 tokens with 48-token overlap.
- Metadata enrichment in both dense and sparse representations.
- BGE-small-en-v1.5 and BM25 retrieval.
- 50 candidates per branch.
- Weighted RRF: dense 0.25, sparse 0.75, k=60.
- No cross-encoder reranking.

The selected configuration is versioned in `configs/optimized.yaml`.

## Evaluation Protocol

The benchmark contains 350 development and 150 held-out questions,
with disjoint annotated evidence IDs.

Retrieval quality uses original document IDs after deduplication.
Questions without annotated evidence are excluded from evidence-based
quality metrics but included in execution and latency measurements.

Live evaluation uses warm models on a Kaggle Tesla T4 with Qdrant Cloud.
Hybrid retrieval executes both branches sequentially.

## Held-out Results

| Configuration | Recall@5 | Recall@10 | Recall@50 | MRR@5 | nDCG@10 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Vanilla dense | 62.12% | 67.77% | 80.82% | 0.5453 | 0.5563 |
| Standalone BM25 | 80.63% | 86.58% | 94.35% | 0.7534 | 0.7710 |
| Optimized hybrid | 83.12% | 89.20% | 95.06% | 0.7566 | 0.7875 |

Optimized hybrid retrieval improved Recall@5 by 21.00 percentage
points over vanilla dense and 2.48 points over standalone BM25.

## Latency

| Configuration | P50 | P95 | P99 |
| --- | ---: | ---: | ---: |
| Vanilla dense | 198.01 ms | 523.20 ms | 1165.06 ms |
| Standalone BM25 | 184.58 ms | 186.78 ms | 187.84 ms |
| Optimized hybrid | 377.50 ms | 381.97 ms | 389.40 ms |

The dense run exhibited elevated tail latency. Its cause was not
established. These measurements do not establish that hybrid retrieval
is inherently faster than dense retrieval.

## Ablation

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

## Limitations

The corpus is a custom evidence-aware subset, not the official
full-corpus benchmark. Development-question BM25 mining may influence
the retrieval distribution.

Document-level evidence coverage does not establish passage-level
sufficiency, answer correctness or faithfulness.

## Artifacts

- `results/retrieval_summary.csv`
- `results/ablation.csv`
- `results/final_evaluation.csv`
- `results/experiment_registry.csv`
- `results/runs/final_retrieval_10000/`

The complete candidate caches are retained separately from the
repository. Run manifests contain their SHA256 fingerprints.
