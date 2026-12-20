"""Qdrant collection management and deterministic batch indexing."""

import os
import time
import uuid
from collections.abc import Sequence

import numpy as np
from qdrant_client import QdrantClient, models
from qdrant_client.http.exceptions import (
    ResponseHandlingException,
    UnexpectedResponse,
)

from enterprise_rag.ingestion.chunking import Chunk


def create_client(
    *,
    location: str | None = None,
    timeout: int = 60,
) -> QdrantClient:
    """Connect to a local index or configured Qdrant server."""
    if location is not None:
        return QdrantClient(location=location, timeout=timeout)

    url = os.environ.get("QDRANT_URL")
    api_key = os.environ.get("QDRANT_API_KEY")

    if not url:
        raise ValueError("QDRANT_URL must be configured")

    return QdrantClient(
        url=url,
        api_key=api_key,
        timeout=timeout,
    )


def ensure_collection(
    client: QdrantClient,
    collection_name: str,
    *,
    dimension: int = 384,
    dense_name: str = "dense",
    sparse_name: str = "sparse",
) -> None:
    """Create a collection or validate its existing vector schema."""
    if dimension <= 0:
        raise ValueError("Vector dimension must be positive")

    if not collection_name.strip():
        raise ValueError("Collection name must not be empty")

    if not dense_name or not sparse_name or dense_name == sparse_name:
        raise ValueError("Vector names must be non-empty and distinct")

    if not client.collection_exists(collection_name):
        client.create_collection(
            collection_name=collection_name,
            vectors_config={
                dense_name: models.VectorParams(
                    size=dimension,
                    distance=models.Distance.COSINE,
                )
            },
            sparse_vectors_config={
                sparse_name: models.SparseVectorParams(
                    modifier=models.Modifier.IDF,
                )
            },
        )

    info = client.get_collection(collection_name)
    params = info.config.params

    dense_config = params.vectors
    sparse_config = params.sparse_vectors

    if not isinstance(dense_config, dict):
        raise TypeError("Collection does not use named dense vectors")

    if set(dense_config) != {dense_name}:
        raise ValueError("Unexpected dense vector configuration")

    dense = dense_config[dense_name]

    if dense.size != dimension or dense.distance != models.Distance.COSINE:
        raise ValueError("Incompatible dense vector configuration")

    if not sparse_config or set(sparse_config) != {sparse_name}:
        raise ValueError("Unexpected sparse vector configuration")

    if sparse_config[sparse_name].modifier != models.Modifier.IDF:
        raise ValueError("Sparse vector must use the IDF modifier")


def ensure_payload_indexes(
    client: QdrantClient,
    collection_name: str,
) -> None:
    """Ensure keyword indexes for supported document filters."""
    schema = client.get_collection(collection_name).payload_schema

    for field in ("source_type", "doc_id"):
        if field in schema:
            if schema[field].data_type != models.PayloadSchemaType.KEYWORD:
                raise ValueError(f"Incompatible payload index: {field}")

            continue

        client.create_payload_index(
            collection_name=collection_name,
            field_name=field,
            field_schema=models.PayloadSchemaType.KEYWORD,
            wait=True,
        )


def compute_point_id(chunk_id: str) -> str:
    """Map a deterministic chunk identity to a supported Qdrant UUID."""
    return str(uuid.uuid5(uuid.NAMESPACE_URL, f"enterprise-rag:{chunk_id}"))


def build_points(
    chunks: Sequence[Chunk],
    dense_vectors: np.ndarray,
    sparse_vectors: Sequence[models.SparseVector],
    *,
    dimension: int = 384,
    dense_name: str = "dense",
    sparse_name: str = "sparse",
) -> list[models.PointStruct]:
    """Combine aligned chunks and embeddings into Qdrant points."""
    if dense_vectors.shape != (len(chunks), dimension):
        raise ValueError("Dense vectors do not align with chunks")

    if len(sparse_vectors) != len(chunks):
        raise ValueError("Sparse vectors do not align with chunks")

    if not np.isfinite(dense_vectors).all():
        raise ValueError("Dense vectors contain non-finite values")

    points = []
    point_ids = set()

    for chunk, dense, sparse in zip(chunks, dense_vectors, sparse_vectors, strict=True):
        point_id = compute_point_id(chunk.chunk_id)

        if point_id in point_ids:
            raise ValueError("Duplicate chunk identity in batch")

        point_ids.add(point_id)

        vectors = {
            dense_name: dense.tolist(),
        }

        if sparse.indices:
            vectors[sparse_name] = sparse

        points.append(
            models.PointStruct(
                id=point_id,
                vector=vectors,
                payload={
                    "record_id": chunk.record_id,
                    "doc_id": chunk.doc_id,
                    "source_type": chunk.source_type,
                    "title": chunk.title,
                    "chunk_index": chunk.chunk_index,
                    "text": chunk.text,
                },
            )
        )

    return points


def upsert_points(
    client: QdrantClient,
    collection_name: str,
    points: Sequence[models.PointStruct],
    *,
    batch_size: int = 128,
    max_attempts: int = 3,
) -> int:
    """Upload bounded batches with retries for transient failures."""
    if batch_size <= 0 or max_attempts <= 0:
        raise ValueError("Batch size and attempts must be positive")

    uploaded = 0

    for start in range(0, len(points), batch_size):
        batch = list(points[start : start + batch_size])

        for attempt in range(max_attempts):
            try:
                result = client.upsert(
                    collection_name=collection_name,
                    points=batch,
                    wait=True,
                )

                if result.status != models.UpdateStatus.COMPLETED:
                    raise RuntimeError("Qdrant upsert was not completed")

                uploaded += len(batch)
                break

            except UnexpectedResponse as exc:
                if exc.status_code not in {408, 429, 500, 502, 503, 504}:
                    raise

                if attempt + 1 == max_attempts:
                    raise

            except ResponseHandlingException:
                if attempt + 1 == max_attempts:
                    raise

            time.sleep(min(2**attempt, 8))

    return uploaded


def count_points(
    client: QdrantClient,
    collection_name: str,
) -> int:
    """Return the exact number of points in a collection."""
    return client.count(
        collection_name=collection_name,
        exact=True,
    ).count
