"""Tests for hybrid-preserving context augmentation."""

import pytest

from enterprise_rag.generation.context_builder import select_augmented_context
from enterprise_rag.ingestion.chunking import Chunk


def make_chunk(identity, doc_id, *, tokens=10, text=None):
    return Chunk(
        chunk_id=identity,
        record_id=doc_id,
        doc_id=doc_id,
        source_type="github",
        title=doc_id,
        chunk_index=0,
        text=identity if text is None else text,
        token_count=tokens,
    )


def test_preserves_hybrid_prefix_and_adds_reranked_evidence():
    a, b, c, d, e = [make_chunk(name, name) for name in "abcde"]

    selected = select_augmented_context(
        [a, b, c, d, e],
        [e, a, d, c, b],
        preserve_chunks=2,
        max_chunks=4,
        max_tokens=40,
        max_chunks_per_document=3,
    )

    assert selected == [a, b, e, d]


def test_respects_document_limit_and_deduplication():
    a = make_chunk("a", "doc1")
    b = make_chunk("b", "doc1")
    c = make_chunk("c", "doc1")
    d = make_chunk("d", "doc2")
    duplicate = make_chunk("duplicate", "doc3", text="a")
    e = make_chunk("e", "doc4")

    selected = select_augmented_context(
        [a, b, c, d, duplicate, e],
        [c, duplicate, e, d, b, a],
        preserve_chunks=2,
        max_chunks=4,
        max_tokens=40,
        max_chunks_per_document=2,
    )

    assert selected == [a, b, e, d]


def test_respects_token_budget():
    a = make_chunk("a", "doc1", tokens=10)
    b = make_chunk("b", "doc2", tokens=10)
    c = make_chunk("c", "doc3", tokens=25)
    d = make_chunk("d", "doc4", tokens=10)

    selected = select_augmented_context(
        [a, b, c, d],
        [c, d, b, a],
        preserve_chunks=2,
        max_chunks=4,
        max_tokens=30,
        max_chunks_per_document=3,
    )

    assert selected == [a, b, d]
    assert sum(chunk.token_count for chunk in selected) <= 30


def test_empty_candidates():
    assert (
        select_augmented_context(
            [],
            [],
            preserve_chunks=10,
            max_chunks=15,
            max_tokens=5760,
            max_chunks_per_document=3,
        )
        == []
    )


@pytest.mark.parametrize("preserve", [0, -1, 15, 16, True, 1.5])
def test_invalid_preserved_count(preserve):
    with pytest.raises(ValueError):
        select_augmented_context(
            [],
            [],
            preserve_chunks=preserve,
            max_chunks=15,
            max_tokens=5760,
            max_chunks_per_document=3,
        )
