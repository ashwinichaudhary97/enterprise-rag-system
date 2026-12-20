"""Offline integration tests for Qdrant indexing."""

import numpy as np
import pytest
from qdrant_client import models

from enterprise_rag.indexing.qdrant_index import (
    build_points,
    count_points,
    create_client,
    ensure_collection,
    upsert_points,
)
from enterprise_rag.ingestion.chunking import Chunk, compute_chunk_id


@pytest.fixture
def client():
    database = create_client(location=":memory:")
    try:
        yield database
    finally:
        database.close()


def test_indexing_and_retrieval(client):
    collection = "test_index"
    ensure_collection(client, collection, dimension=3)
    ensure_collection(client, collection, dimension=3)

    chunks = [
        Chunk(
            chunk_id=compute_chunk_id(f"record-{i}", 0, text),
            record_id=f"record-{i}",
            doc_id=f"document-{i}",
            source_type=source,
            title=f"Document {i}",
            chunk_index=0,
            text=text,
            token_count=len(text.split()),
        )
        for i, (text, source) in enumerate(
            [
                ("authentication timeout", "jira"),
                ("database migration", "confluence"),
                ("the and is", "slack"),
            ]
        )
    ]

    dense = np.eye(3, dtype=np.float32)

    sparse = [
        models.SparseVector(indices=[10], values=[1.0]),
        models.SparseVector(indices=[20], values=[1.0]),
        models.SparseVector(indices=[], values=[]),
    ]

    points = build_points(chunks, dense, sparse, dimension=3)

    assert "sparse" not in points[2].vector

    assert upsert_points(client, collection, points, batch_size=2) == 3

    upsert_points(client, collection, points)

    assert count_points(client, collection) == 3

    dense_hits = client.query_points(
        collection_name=collection,
        query=[1.0, 0.0, 0.0],
        using="dense",
        limit=1,
    ).points

    assert dense_hits[0].payload["doc_id"] == "document-0"

    sparse_hits = client.query_points(
        collection_name=collection,
        query=models.SparseVector(indices=[20], values=[1.0]),
        using="sparse",
        limit=1,
    ).points

    assert sparse_hits[0].payload["doc_id"] == "document-1"

    filtered_hits = client.query_points(
        collection_name=collection,
        query=[1.0, 0.0, 0.0],
        using="dense",
        query_filter=models.Filter(
            must=[
                models.FieldCondition(
                    key="source_type",
                    match=models.MatchValue(value="confluence"),
                )
            ]
        ),
        limit=3,
    ).points

    assert len(filtered_hits) == 1
    assert filtered_hits[0].payload["doc_id"] == "document-1"


def test_incompatible_dimension_rejected(client):
    ensure_collection(client, "test_index", dimension=3)

    with pytest.raises(ValueError):
        ensure_collection(client, "test_index", dimension=4)


def test_incompatible_vector_name_rejected(client):
    ensure_collection(client, "test_index")

    with pytest.raises(ValueError):
        ensure_collection(client, "test_index", dense_name="other_dense")
