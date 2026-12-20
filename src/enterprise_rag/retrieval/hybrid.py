"""Live weighted hybrid retrieval."""

import time
from dataclasses import dataclass, replace

from enterprise_rag.retrieval.fusion import reciprocal_rank_fusion
from enterprise_rag.retrieval.search import SearchHit, SearchResult, search


@dataclass(frozen=True)
class HybridSearchResult:
    method: str
    hits: list[SearchHit]
    encoding_ms: float
    search_ms: float
    fusion_ms: float
    total_ms: float


def fuse_hits(
    dense: SearchResult,
    sparse: SearchResult,
    *,
    dense_weight: float = 0.25,
    sparse_weight: float = 0.75,
    rrf_k: int = 60,
) -> list[SearchHit]:
    """Fuse chunk rankings while retaining original payloads."""
    payloads = {hit.point_id: hit for result in (dense, sparse) for hit in result.hits}

    ranking = reciprocal_rank_fusion(
        [
            [hit.point_id for hit in dense.hits],
            [hit.point_id for hit in sparse.hits],
        ],
        weights=[dense_weight, sparse_weight],
        k=rrf_k,
    )

    return [
        replace(payloads[point_id], rank=rank, score=score)
        for rank, (point_id, score) in enumerate(ranking, start=1)
    ]


def hybrid_search(
    client,
    collection_name,
    query,
    *,
    dense_embedder,
    sparse_embedder,
    top_k: int = 50,
    dense_name: str = "dense",
    sparse_name: str = "sparse",
    dense_weight: float = 0.25,
    sparse_weight: float = 0.75,
    rrf_k: int = 60,
    source_types: list[str] | None = None,
) -> HybridSearchResult:
    """Retrieve both branches and measure complete retrieval latency."""
    started = time.perf_counter()

    common = {
        "top_k": top_k,
        "dense_name": dense_name,
        "sparse_name": sparse_name,
        "source_types": source_types,
    }

    dense = search(
        client,
        collection_name,
        query,
        method="dense",
        dense_embedder=dense_embedder,
        **common,
    )

    sparse = search(
        client,
        collection_name,
        query,
        method="sparse",
        sparse_embedder=sparse_embedder,
        **common,
    )

    fusion_started = time.perf_counter()

    hits = fuse_hits(
        dense,
        sparse,
        dense_weight=dense_weight,
        sparse_weight=sparse_weight,
        rrf_k=rrf_k,
    )

    fusion_ms = (time.perf_counter() - fusion_started) * 1000

    return HybridSearchResult(
        method="hybrid",
        hits=hits,
        encoding_ms=dense.encoding_ms + sparse.encoding_ms,
        search_ms=dense.search_ms + sparse.search_ms,
        fusion_ms=fusion_ms,
        total_ms=(time.perf_counter() - started) * 1000,
    )
