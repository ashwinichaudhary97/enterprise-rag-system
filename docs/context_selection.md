# Context Selection and Deduplication

## Experimental Setup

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

## Results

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

## Decision

Use unique-document selection as the working context strategy.
Both context budgets remain available.

The existing retrieval metrics already deduplicate document
IDs. Context selection improves the document coverage of
the selected chunks rather than the underlying retrieval ranking.

Document-level coverage does not establish that the selected
chunk contains all required information. Answer correctness
and faithfulness require separate generation evaluation.

## Artifacts

- Implementation: `src/enterprise_rag/generation/context_builder.py`
- Evaluation: `scripts/evaluate_context_selection.py`
- Results: `results/runs/context_selection_10000/`
- Registry: `results/context_experiment_registry.csv`
