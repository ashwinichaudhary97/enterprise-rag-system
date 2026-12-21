"""Offline context selection tests."""

import pytest

from enterprise_rag.generation.context_builder import select_context
from enterprise_rag.ingestion.chunking import Chunk


def make_chunk(index, doc_id, text=None, tokens=10):
    return Chunk(
        chunk_id=f"chunk-{index}",
        record_id=f"record-{doc_id}",
        doc_id=doc_id,
        source_type="jira",
        title="Project",
        chunk_index=index,
        text=text if text is not None else f"Content {index}",
        token_count=tokens,
    )


@pytest.fixture
def candidates():
    return [
        make_chunk(0, "a"),
        make_chunk(1, "a"),
        make_chunk(2, "b"),
        make_chunk(3, "a"),
        make_chunk(4, "c"),
        make_chunk(5, "d"),
        make_chunk(6, "e"),
    ]


@pytest.mark.parametrize(
    ("strategy", "expected"),
    [
        ("ranked", ["a", "a", "b", "a", "c"]),
        ("unique_document", ["a", "b", "c", "d", "e"]),
        ("limited_repetition", ["a", "a", "b", "c", "d"]),
    ],
)
def test_selection_strategies(candidates, strategy, expected):
    selected = select_context(candidates, max_chunks=5, strategy=strategy)

    assert [chunk.doc_id for chunk in selected] == expected


def test_exact_duplicate_text_removed():
    candidates = [
        make_chunk(0, "a", text="Same text"),
        make_chunk(1, "b", text="Same text"),
        make_chunk(2, "c", text="Different text"),
    ]

    selected = select_context(candidates, strategy="limited_repetition")

    assert [chunk.doc_id for chunk in selected] == ["a", "c"]


def test_token_budget_skips_oversized_candidate():
    candidates = [
        make_chunk(0, "a", tokens=20),
        make_chunk(1, "b", tokens=5),
        make_chunk(2, "c", tokens=5),
    ]

    selected = select_context(candidates, max_tokens=10)

    assert [chunk.doc_id for chunk in selected] == ["b", "c"]
    assert sum(chunk.token_count for chunk in selected) == 10


def test_short_and_empty_candidate_lists(candidates):
    assert select_context([]) == []
    assert select_context(candidates[:1]) == candidates[:1]


@pytest.mark.parametrize(
    "kwargs",
    [
        {"max_chunks": 0},
        {"max_tokens": 0},
        {"strategy": "invalid"},
    ],
)
def test_invalid_configuration(candidates, kwargs):
    with pytest.raises(ValueError):
        select_context(candidates, **kwargs)


def test_custom_document_limit():
    candidates = [
        make_chunk(0, "a"),
        make_chunk(1, "a"),
        make_chunk(2, "a"),
        make_chunk(3, "a"),
        make_chunk(4, "b"),
        make_chunk(5, "c"),
    ]

    selected = select_context(
        candidates,
        max_chunks=5,
        strategy="limited_repetition",
        max_chunks_per_document=3,
    )

    assert [chunk.chunk_index for chunk in selected] == [0, 1, 2, 4, 5]


def test_custom_document_limit_respects_budgets():
    candidates = [
        make_chunk(0, "a", tokens=10),
        make_chunk(1, "a", tokens=10),
        make_chunk(2, "a", tokens=10),
        make_chunk(3, "b", tokens=5),
    ]

    selected = select_context(
        candidates,
        max_chunks=3,
        max_tokens=25,
        strategy="limited_repetition",
        max_chunks_per_document=3,
    )

    assert [chunk.chunk_index for chunk in selected] == [0, 1, 3]
    assert sum(chunk.token_count for chunk in selected) == 25


@pytest.mark.parametrize("limit", [0, -1, 1.5, True, "3"])
def test_invalid_custom_document_limit(candidates, limit):
    with pytest.raises(ValueError):
        select_context(
            candidates,
            strategy="limited_repetition",
            max_chunks_per_document=limit,
        )


@pytest.mark.parametrize("strategy", ["ranked", "unique_document"])
def test_custom_limit_requires_limited_repetition(candidates, strategy):
    with pytest.raises(ValueError):
        select_context(
            candidates,
            strategy=strategy,
            max_chunks_per_document=3,
        )
