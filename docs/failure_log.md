# Failure Log

Technical findings and evidence-driven engineering decisions.

| Finding | Root cause | Evidence | Resolution/decision |
| --- | --- | --- | --- |
| Conflicting document identities | Distinct records shared original document IDs | Four conflicting IDs, including a required evidence ID | Introduced deterministic record identities while preserving original benchmark IDs and document versions. |
| Serialized email content | Email messages stored as JSON and Python string lists | 80,006 records matched conservative normalization rules | Implemented targeted normalization with raw content preservation. |
| Cross-platform artifact hash mismatch | Git line-ending conversion altered hashed file bytes | Original SHA256 values recovered after restoring the expected line endings | Configured explicit Git attributes for manifests, lockfiles and benchmark artifacts. |
| Dense retrieval underperformance | Unconfirmed | Dense Recall@5 of 56.20% versus BM25 at 71.31%; combined candidate recall of 93.35% | Retained BM25 as the strongest measured baseline and preserved both candidate rankings for controlled experiments. |
| Source-aware chunking reduced top-five hybrid recall | Ranking bottleneck; exact semantic and scoring causes vary by query | 27 of 28 regression instances retained or improved candidate evidence coverage | Retained normalized fixed chunking; preserved source-aware alternatives and evaluated ranking failure cases. |
| Cross-encoder reranking did not improve evidence coverage meaningfully | Root cause not established; tested relevance scoring did not consistently improve the existing hybrid ranking | Recall@5 changed by +0.03 pp at depth 20 and -1.14 pp at depth 50; top-50 scoring P95 was 483.98 ms | Retain weighted RRF without reranking; preserve implementation and experiment results |
| Elevated dense retrieval tail latency | Root cause not established | Held-out P95 of 523.20 ms versus P50 of 198.01 ms | Preserve measured latency and avoid claims of inherent hybrid speedup. |
| Generated citation format mismatch | Exact cause unconfirmed; initial output violated the inline citation contract | Live validation rejected the initial response; a subsequent request passed after explicit formatting rules and examples were added | Strengthened the prompt while retaining strict response validation. |
| Anonymous inference failed after GPU quota exhaustion | ZeroGPU allocation rejected the request | HTTP 429 and ZeroGPUQuotaExceeded in container logs | Implemented and verified CPU fallback, then made CPU inference the default. Consecutive hosted requests succeeded without GPU allocation. |

Supporting analysis:

- [Corpus analysis](evaluation_methodology.md#corpus-analysis)
- [Corpus preparation](evaluation_methodology.md#corpus-preparation)
- [Baseline retrieval](evaluation_methodology.md#baseline-retrieval)
- [Chunking experiments](evaluation_methodology.md#chunking-experiment)
- [Reranking experiments](evaluation_methodology.md#reranking-experiment)
- [Final retrieval evaluation](evaluation_methodology.md#final-retrieval)

See [evaluation methodology](evaluation_methodology.md) for execution coverage and benchmark limitations.
