"""Offline tests for reranking and pair token budgets."""

import pytest
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from tokenizers.processors import TemplateProcessing

from enterprise_rag.ingestion.chunking import Chunk
from enterprise_rag.retrieval.reranking import (
    prepare_pair,
    rerank_candidates,
)


@pytest.fixture
def tokenizer():
    words = [
        "[UNK]",
        "[CLS]",
        "[SEP]",
        "query",
        "word",
        "Source",
        "Title",
        ":",
        "jira",
        "Project",
    ]

    vocab = {word: index for index, word in enumerate(words)}

    tokenizer = Tokenizer(WordLevel(vocab, unk_token="[UNK]"))

    tokenizer.pre_tokenizer = Whitespace()

    tokenizer.post_processor = TemplateProcessing(
        single="[CLS] $A [SEP]",
        pair="[CLS] $A [SEP] $B:1 [SEP]:1",
        special_tokens=[
            ("[CLS]", vocab["[CLS]"]),
            ("[SEP]", vocab["[SEP]"]),
        ],
    )

    return tokenizer


def make_chunk(text):
    return Chunk(
        chunk_id="chunk-1",
        record_id="record-1",
        doc_id="doc-1",
        source_type="jira",
        title="Project",
        chunk_index=0,
        text=text,
        token_count=len(text.split()),
    )


def test_reranking_preserves_tail():
    result = rerank_candidates(
        ["a", "b", "c", "d", "e"],
        [0.1, 0.8, 0.4],
        depth=3,
    )

    assert result == ["b", "c", "a", "d", "e"]


def test_reranking_reuses_scores_for_smaller_depth():
    result = rerank_candidates(
        ["a", "b", "c", "d"],
        [0.1, 0.8, 0.9, 1.0],
        depth=2,
    )

    assert result == ["b", "a", "c", "d"]


def test_reranking_ties_preserve_original_order():
    assert rerank_candidates(
        ["a", "b", "c"],
        [0.5, 0.5, 0.5],
        depth=3,
    ) == ["a", "b", "c"]


def test_reranking_short_and_empty_candidates():
    assert rerank_candidates(["a"], [0.2], depth=50) == ["a"]

    assert rerank_candidates([], [], depth=50) == []


@pytest.mark.parametrize(
    "scores",
    [[float("nan")], [float("inf")], []],
)
def test_invalid_scores(scores):
    with pytest.raises(ValueError):
        rerank_candidates(["a"], scores, depth=1)


def test_duplicate_candidates_rejected():
    with pytest.raises(ValueError):
        rerank_candidates(["a", "a"], [0.1, 0.2], depth=2)


def test_pair_preserves_content_and_metadata(tokenizer):
    chunk = make_chunk("word word word")

    query, document = prepare_pair(
        "query",
        chunk,
        tokenizer,
        max_input_tokens=32,
    )

    assert query == "query"
    assert "Source: jira" in document
    assert "Title: Project" in document
    assert document.endswith(chunk.text)

    assert len(tokenizer.encode(query, document).ids) <= 32


def test_pair_reduces_metadata_before_content(tokenizer):
    chunk = make_chunk("word word word word")

    query, document = prepare_pair(
        "query",
        chunk,
        tokenizer,
        max_input_tokens=9,
    )

    assert document.endswith(chunk.text)

    assert len(tokenizer.encode(query, document).ids) <= 9


def test_pair_truncates_content_when_required(tokenizer):
    chunk = make_chunk(" ".join(["word"] * 20))

    query, document = prepare_pair(
        "query",
        chunk,
        tokenizer,
        max_input_tokens=10,
    )

    assert document == " ".join(["word"] * 6)
    assert len(chunk.text.split()) == 20

    assert len(tokenizer.encode(query, document).ids) == 10


def test_query_without_document_budget_rejected(tokenizer):
    with pytest.raises(ValueError):
        prepare_pair(
            "query query query query",
            make_chunk("word"),
            tokenizer,
            max_input_tokens=7,
        )
