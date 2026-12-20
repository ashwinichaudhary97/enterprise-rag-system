"""Independent dense and sparse retrieval from Qdrant."""

import time
from dataclasses import dataclass
from typing import Literal

from qdrant_client import QdrantClient, models

from enterprise_rag.indexing.embeddings import DenseEmbedder
from enterprise_rag.indexing.sparse_embeddings import SparseEmbedder

RetrievalMethod = Literal["dense", "sparse"]


@dataclass(frozen=True)
class SearchHit:
    point_id: str
    record_id: str
    doc_id: str
    source_type: str
    title: str
    chunk_index: int
    text: str
    rank: int
    score: float


@dataclass(frozen=True)
class SearchResult:
    method: RetrievalMethod
    hits: list[SearchHit]
    encoding_ms: float
    search_ms: float
    total_ms: float


def build_source_filter(
    source_types: list[str] | None,
) -> models.Filter | None:
    """Restrict retrieval to explicitly requested sources."""
    if source_types is None:
        return None

    if not source_types or any(
        not isinstance(source, str) or not source.strip() for source in source_types
    ):
        raise ValueError("Source types must be non-empty strings")

    return models.Filter(
        must=[
            models.FieldCondition(
                key="source_type",
                match=models.MatchAny(any=sorted(set(source_types))),
            )
        ]
    )


def search(
    client: QdrantClient,
    collection_name: str,
    query: str,
    *,
    method: RetrievalMethod,
    dense_embedder: DenseEmbedder | None = None,
    sparse_embedder: SparseEmbedder | None = None,
    top_k: int = 50,
    dense_name: str = "dense",
    sparse_name: str = "sparse",
    source_types: list[str] | None = None,
) -> SearchResult:
    """Retrieve ranked chunks using one representation."""
    if not isinstance(query, str) or not query.strip():
        raise ValueError("Query must be a non-empty string")

    if top_k <= 0:
        raise ValueError("top_k must be positive")

    started = time.perf_counter()
    query_filter = build_source_filter(source_types)

    encoding_started = time.perf_counter()

    if method == "dense":
        if dense_embedder is None:
            raise ValueError("Dense embedder is required")

        vector = dense_embedder.embed_queries([query])[0].tolist()
        vector_name = dense_name

    elif method == "sparse":
        if sparse_embedder is None:
            raise ValueError("Sparse embedder is required")

        vector = sparse_embedder.embed_queries([query])[0]
        vector_name = sparse_name

    else:
        raise ValueError(f"Unsupported retrieval method: {method}")

    encoding_ms = (time.perf_counter() - encoding_started) * 1000

    if method == "sparse" and not vector.indices:
        return SearchResult(
            method=method,
            hits=[],
            encoding_ms=encoding_ms,
            search_ms=0.0,
            total_ms=(time.perf_counter() - started) * 1000,
        )

    search_started = time.perf_counter()

    response = client.query_points(
        collection_name=collection_name,
        query=vector,
        using=vector_name,
        query_filter=query_filter,
        limit=top_k,
        with_payload=True,
        with_vectors=False,
    )

    search_ms = (time.perf_counter() - search_started) * 1000

    hits = []

    for rank, point in enumerate(response.points, start=1):
        payload = point.payload

        if payload is None:
            raise RuntimeError(f"Missing payload for point {point.id}")

        hits.append(
            SearchHit(
                point_id=str(point.id),
                record_id=payload["record_id"],
                doc_id=payload["doc_id"],
                source_type=payload["source_type"],
                title=payload["title"],
                chunk_index=payload["chunk_index"],
                text=payload["text"],
                rank=rank,
                score=float(point.score),
            )
        )

    return SearchResult(
        method=method,
        hits=hits,
        encoding_ms=encoding_ms,
        search_ms=search_ms,
        total_ms=(time.perf_counter() - started) * 1000,
    )
