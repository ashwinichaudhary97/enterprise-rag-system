"""Offline tests for token-aware document chunking."""

import pytest
from tokenizers import Tokenizer
from tokenizers.models import WordPiece
from tokenizers.pre_tokenizers import Whitespace
from tokenizers.processors import TemplateProcessing

from enterprise_rag.ingestion.chunking import chunk_document
from enterprise_rag.ingestion.tokenizer import count_tokens


@pytest.fixture
def tokenizer():
    vocab = {
        "[UNK]": 0,
        "[CLS]": 1,
        "[SEP]": 2,
        "alpha": 3,
        "beta": 4,
        "gamma": 5,
        "delta": 6,
        "epsilon": 7,
        "zeta": 8,
        "eta": 9,
        "theta": 10,
    }

    tokenizer = Tokenizer(WordPiece(vocab, unk_token="[UNK]"))
    tokenizer.pre_tokenizer = Whitespace()
    tokenizer.post_processor = TemplateProcessing(
        single="[CLS] $A [SEP]",
        special_tokens=[("[CLS]", 1), ("[SEP]", 2)],
    )

    return tokenizer


@pytest.fixture
def record():
    return {
        "record_id": "record-1",
        "doc_id": "document-1",
        "source_type": "gmail",
        "title": "Example document",
        "raw_content": "alpha beta gamma delta epsilon zeta eta theta",
        "content": "alpha beta gamma delta",
    }


def test_short_document_preserved(tokenizer, record):
    chunks = chunk_document(record, tokenizer)

    assert len(chunks) == 1
    assert chunks[0].text == record["raw_content"]
    assert chunks[0].token_count == 8


def test_overlapping_windows(tokenizer, record):
    chunks = chunk_document(record, tokenizer, chunk_size=4, overlap=2)

    assert [chunk.text.split() for chunk in chunks] == [
        ["alpha", "beta", "gamma", "delta"],
        ["gamma", "delta", "epsilon", "zeta"],
        ["epsilon", "zeta", "eta", "theta"],
    ]

    assert [chunk.chunk_index for chunk in chunks] == [0, 1, 2]


def test_deterministic_chunk_ids(tokenizer, record):
    first = chunk_document(record, tokenizer, chunk_size=4, overlap=2)
    second = chunk_document(record, tokenizer, chunk_size=4, overlap=2)

    assert first == second
    assert len({chunk.chunk_id for chunk in first}) == len(first)


def test_metadata_preserved(tokenizer, record):
    chunks = chunk_document(record, tokenizer, chunk_size=4, overlap=2)

    for chunk in chunks:
        assert chunk.record_id == record["record_id"]
        assert chunk.doc_id == record["doc_id"]
        assert chunk.source_type == record["source_type"]
        assert chunk.title == record["title"]


def test_content_representation(tokenizer, record):
    raw = chunk_document(record, tokenizer)
    normalized = chunk_document(record, tokenizer, content_field="content")

    assert raw[0].text == record["raw_content"]
    assert normalized[0].text == record["content"]
    assert raw[0].chunk_id != normalized[0].chunk_id


def test_token_budget(tokenizer, record):
    chunks = chunk_document(
        record,
        tokenizer,
        chunk_size=4,
        overlap=1,
        max_input_tokens=6,
    )

    for chunk in chunks:
        assert chunk.token_count <= 4
        assert chunk.token_count == count_tokens(tokenizer, chunk.text)
        assert count_tokens(tokenizer, chunk.text, add_special_tokens=True) <= 6


def test_whitespace_preservation(tokenizer, record):
    record["raw_content"] = "  alpha\nbeta\tgamma  "

    chunks = chunk_document(record, tokenizer)

    assert chunks[0].text == record["raw_content"]


@pytest.mark.parametrize(
    "settings",
    [
        {"chunk_size": 0},
        {"chunk_size": 4, "overlap": 4},
        {"overlap": -1},
        {"chunk_size": 512},
        {"content_field": "unknown"},
    ],
)
def test_invalid_configuration(tokenizer, record, settings):
    with pytest.raises(ValueError):
        chunk_document(record, tokenizer, **settings)


def test_empty_content_rejected(tokenizer, record):
    record["raw_content"] = "   "

    with pytest.raises(ValueError):
        chunk_document(record, tokenizer)
