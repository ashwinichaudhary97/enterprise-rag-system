# Metadata Enrichment

## Representation

Document titles and source types are prepended to chunk text
before dense embedding and BM25 encoding. Metadata inclusion
is independently configurable for each retrieval branch.

The metadata prefix is limited to 64 tokens, with the combined
embedding input constrained to the model's 512-token limit.
Original chunk content and point identities remain unchanged.

## Experimental Setup

- 10,000 corpus records and 46,705 chunks.
- Normalized content, fixed 384-token chunks, 48-token overlap.
- Identical chunk artifact before and after enrichment.
- 350 development questions, including 329 with annotated evidence.
- 50 retrieval candidates per branch.
- RRF constant of 60.

All enriched inputs passed token-budget validation. The maximum
observed input length was 450 tokens.

## Standalone Retrieval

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

## Independent Enrichment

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

## Selection

Retain title and source enrichment in both branches, with
25:75 weighted RRF as the working retrieval configuration.

Candidate union recall reached 94.32%, compared with 75.73%
Recall@5. This indicates remaining early-ranking limitations.

## Reproducibility

- Configuration: `configs/metadata.yaml`
- Representation comparison: `scripts/compare_representations.py`
- Standalone and fusion results: `results/runs/metadata_10000/`
- Independent comparison: `results/runs/metadata_comparison_10000/`
- Experiment registry: `results/experiment_registry.csv`

Results are measured on the development split of the custom
evidence-aware corpus. Hybrid comparisons use cached candidate
rankings and do not include live hybrid latency measurements.
