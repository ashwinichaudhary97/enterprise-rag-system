# Corpus Indexing

## Configuration

- Corpus: 10,000 records from the prepared EnterpriseRAG-Bench subset.
- Chunking: fixed 384-token windows with 48-token overlap.
- Dense embeddings: BAAI/bge-small-en-v1.5, 384 dimensions.
- Sparse embeddings: FastEmbed BM25 with corpus-specific average
  chunk length and Qdrant server-side IDF.
- Storage: Qdrant Cloud with named dense and sparse vectors.
- Compute: one NVIDIA Tesla T4 GPU on Kaggle.

## Results

| Metric | Result |
|---|---:|
| Indexed records | 10,000 |
| Indexed chunks | 47,670 |
| Exact Qdrant point count | 47,670 |
| Indexing throughput | 59 chunks/sec |
| Total pipeline time | 15.90 min |

Both dense and sparse retrieval passed functional smoke tests.
Retrieval quality is not established by these checks.

## Implementation

The indexing pipeline verifies the prepared corpus against its
versioned manifest, persists token-aware chunks as Parquet, and
generates dense and sparse representations in bounded batches.

Configuration-specific collection names and deterministic point
IDs support repeatable indexing without duplicate points.
Document identities and source metadata are retained for
retrieval evaluation and filtering.

One chunk produced an empty sparse representation and was
indexed using its dense vector only.

## Reproduction

The indexing script is `scripts/build_index.py`.
The execution workflow is in `notebooks/03_corpus_indexing.ipynb`.

Versioned artifacts:

- [Chunk manifest](../data/manifests/chunks_10000_manifest.json)
- [Index manifest](../data/manifests/index_10000_manifest.json)
- [Index verification](../data/manifests/index_10000_verification.json)

The manifests record the corpus hash, configuration, model
revision, dependency lock hash, chunk artifact hash and BM25
resource hashes.

Re-execution can reuse verified chunks and repeat deterministic
upserts. Previously uploaded batches are not skipped.
