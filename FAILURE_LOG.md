# Failure Log

Technical findings and evidence-driven engineering decisions.

| Finding | Root cause | Evidence | Resolution/decision |
| --- | --- | --- | --- |
| Conflicting document identities | Distinct records shared original document IDs | Four conflicting IDs, including a required evidence ID | Introduced deterministic record identities while preserving original benchmark IDs and document versions. |
| Serialized email content | Email messages stored as JSON and Python string lists | 80,006 records matched conservative normalization rules | Implemented targeted normalization with raw content preservation. |
| Cross-platform artifact hash mismatch | Git line-ending conversion altered hashed file bytes | Original SHA256 values recovered after restoring the expected line endings | Configured explicit Git attributes for manifests, lockfiles and benchmark artifacts. |
| Dense retrieval underperformance | Unconfirmed | Dense Recall@5 of 56.20% versus BM25 at 71.31%; combined candidate recall of 93.35% | Retained BM25 as the strongest measured baseline and preserved both candidate rankings for controlled experiments. |
| Source-aware chunking reduced top-five hybrid recall | Ranking bottleneck; exact semantic and scoring causes vary by query | 27 of 28 regression instances retained or improved candidate evidence coverage | Retained normalized fixed chunking; preserved source-aware alternatives and evaluated ranking failure cases. |
| Direct cross-encoder reranking gave limited gains | Root cause not established; relevance scoring did not consistently improve hybrid ranking | Development Recall@5 +0.03 pp at depth 20 and −1.14 pp at depth 50; top-50 scoring P95 483.98 ms | Direct reranking rejected; later weighted rank fusion improved offline retrieval to 85.39% test Recall@5. Not deployed due to CPU overhead and generation trade-offs. |
| Elevated dense retrieval tail latency | Root cause not established | Held-out P95 of 523.20 ms versus P50 of 198.01 ms | Preserve measured latency and avoid claims of inherent hybrid speedup. |
| Generated citation format mismatch | Exact cause unconfirmed; initial output violated the inline citation contract | Live validation rejected the initial response; a subsequent request passed after explicit formatting rules and examples were added | Strengthened the prompt while retaining strict response validation. |
| Anonymous inference failed after GPU quota exhaustion | ZeroGPU allocation rejected the request | HTTP 429 and ZeroGPUQuotaExceeded in container logs | Implemented and verified CPU fallback, then made CPU inference the default. Consecutive hosted requests succeeded without GPU allocation. |
| Provider refusals | Qubrid content-safety check | 42 generation requests blocked in the extended 150-question evaluation | Preserve failure records; do not treat these as valid answer judgments. Outstanding. |
| Generation output validation | Truncation or malformed output | 3 length terminations, 1 malformed inline citation | Strict validation retained; outstanding in the extended evaluation. |
| Judge truncation | Output length limit reached | 7 initial failures; recovery added 2 valid judgments, leaving 5 unresolved | Preserve saved answers and checkpointed judgments; 99/150 valid judgments overall. |
| Question-aware selection and prompt revisions | Evidence/specific answer coverage trade-offs; exact causes vary | 52 matched: correctness 80.77% → 78.85%; prompt-only 22 matched: 52.27% → 45.45% | Rejected; retain selected prompt and context policy. |
| Increased context diversity | Fewer complementary chunks from the same document is a plausible mechanism, not a proven cause | Depth 100, cap 1: dev correctness 97.37% → 89.47% across 19 matched questions | Retain depth 50 and cap 3. |
| CPU weighted cross-encoder cost | Additional pairwise model inference | Mean local CPU reranking/selection 31.45 s, P50 29.99 s (10 questions) | Retain best offline ranking experiment; do not enable in CPU-first demo. |
| Semantic retrieval weakness | Cause not fully established; paraphrasing and representation are candidate mechanisms | 38 test questions, 57.89% Recall@5 with selected hybrid; 20 valid generation judgments, 45% correctness before recovery | Future work: query rewriting, adaptive fusion, parent-document or late chunking. Metadata enrichment already implemented. |
| Conflicting information | Version precedence may be ambiguous | Hybrid Recall@5 100% on 6 test questions; 4/6 valid generation judgments, all correct; two provider blocks | Preserve document versions and evidence-based abstention; dedicated supersession handling remains future work. |

Supporting analysis:

- [Corpus analysis](EVALUATION_METHODOLOGY.md#corpus-analysis)
- [Corpus preparation](EVALUATION_METHODOLOGY.md#corpus-preparation)
- [Baseline retrieval](EVALUATION_METHODOLOGY.md#baseline-retrieval)
- [Chunking experiments](EVALUATION_METHODOLOGY.md#chunking-experiment)
- [Reranking experiments](EVALUATION_METHODOLOGY.md#reranking-experiment)
- [Final retrieval evaluation](EVALUATION_METHODOLOGY.md#final-retrieval)

See [evaluation methodology](EVALUATION_METHODOLOGY.md) for execution coverage and benchmark limitations.
