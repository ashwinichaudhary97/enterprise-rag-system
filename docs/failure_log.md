# Failure Log

Technical findings and evidence-driven engineering decisions.

| Finding | Root cause | Evidence | Resolution/decision |
| --- | --- | --- | --- |
| Conflicting document identities | Distinct records shared original document IDs | Four conflicting IDs, including a required evidence ID | Introduced deterministic record identities while preserving original benchmark IDs and document versions. |
| Serialized email content | Email messages stored as JSON and Python string lists | 80,006 records matched conservative normalization rules | Implemented targeted normalization with raw content preservation. |

Supporting analysis: [Corpus analysis](corpus_analysis.md) and
[Corpus preparation](corpus_preparation.md).
