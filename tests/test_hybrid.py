"""Offline tests for live hybrid retrieval."""

from unittest.mock import patch

from enterprise_rag.retrieval.hybrid import fuse_hits, hybrid_search
from enterprise_rag.retrieval.search import SearchHit, SearchResult


def make_result(method, ids):
    return SearchResult(
        method=method,
        hits=[
            SearchHit(
                point_id=point_id,
                record_id=f"record-{point_id}",
                doc_id=f"doc-{point_id}",
                source_type="jira",
                title="Project",
                chunk_index=0,
                text=f"Content {point_id}",
                rank=rank,
                score=1.0,
            )
            for rank, point_id in enumerate(ids, start=1)
        ],
        encoding_ms=1.0,
        search_ms=2.0,
        total_ms=3.0,
    )


def test_weighted_fusion_preserves_payloads():
    dense = make_result("dense", ["a", "b"])
    sparse = make_result("sparse", ["c", "b"])

    hits = fuse_hits(dense, sparse)

    assert [hit.point_id for hit in hits] == ["b", "c", "a"]
    assert [hit.rank for hit in hits] == [1, 2, 3]
    assert hits[0].text == "Content b"
    assert hits[0].doc_id == "doc-b"


def test_empty_sparse_branch():
    dense = make_result("dense", ["a", "b"])
    sparse = make_result("sparse", [])

    assert [hit.point_id for hit in fuse_hits(dense, sparse)] == ["a", "b"]


def test_empty_rankings():
    assert (
        fuse_hits(
            make_result("dense", []),
            make_result("sparse", []),
        )
        == []
    )


def test_live_hybrid_forwards_filters():
    with patch(
        "enterprise_rag.retrieval.hybrid.search",
        side_effect=[
            make_result("dense", ["a", "b"]),
            make_result("sparse", ["c", "b"]),
        ],
    ) as mocked:
        result = hybrid_search(
            None,
            "collection",
            "query",
            dense_embedder=None,
            sparse_embedder=None,
            source_types=["jira", "slack"],
        )

    assert mocked.call_count == 2

    for call in mocked.call_args_list:
        assert call.kwargs["source_types"] == ["jira", "slack"]
        assert call.kwargs["top_k"] == 50

    assert result.method == "hybrid"
    assert result.encoding_ms == 2.0
    assert result.search_ms == 4.0
    assert result.total_ms >= result.fusion_ms
    assert len(result.hits) == 3
