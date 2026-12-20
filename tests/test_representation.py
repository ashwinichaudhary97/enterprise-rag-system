"""Tests for metadata-enriched retrieval representations."""

from dataclasses import replace

import pytest
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from tokenizers.processors import TemplateProcessing

from enterprise_rag.indexing.representation import build_representation
from enterprise_rag.ingestion.chunking import Chunk
from enterprise_rag.ingestion.tokenizer import count_tokens


@pytest.fixture
def tokenizer():
    tokenizer = Tokenizer(
        WordLevel(
            {
                "[UNK]": 0,
                "[CLS]": 1,
                "[SEP]": 2,
                "Source": 3,
                "Title": 4,
                ":": 5,
                "linear": 6,
                "Autoscaling": 7,
                "Capacity": 8,
                "forecast": 9,
            },
            unk_token="[UNK]",
        )
    )
    tokenizer.pre_tokenizer = Whitespace()
    tokenizer.post_processor = TemplateProcessing(
        single="[CLS] $A [SEP]",
        special_tokens=[("[CLS]", 1), ("[SEP]", 2)],
    )
    return tokenizer


@pytest.fixture
def chunk():
    return Chunk(
        chunk_id="chunk-1",
        record_id="record-1",
        doc_id="document-1",
        source_type="linear",
        title="Autoscaling",
        chunk_index=0,
        text="Capacity forecast",
        token_count=2,
    )


def test_disabled_metadata_preserves_text(chunk, tokenizer):
    assert build_representation(chunk, tokenizer) == chunk.text


@pytest.mark.parametrize(
    ("include_title", "include_source", "expected"),
    [
        (True, False, "Title: Autoscaling\n\n"),
        (False, True, "Source: linear\n\n"),
        (
            True,
            True,
            "Source: linear\nTitle: Autoscaling\n\n",
        ),
    ],
)
def test_independent_metadata_fields(chunk, tokenizer, include_title, include_source, expected):
    result = build_representation(
        chunk,
        tokenizer,
        include_title=include_title,
        include_source=include_source,
    )

    assert result == expected + chunk.text


def test_long_title_respects_metadata_budget(chunk, tokenizer):
    chunk = replace(chunk, title="Autoscaling " * 200)

    result = build_representation(
        chunk,
        tokenizer,
        include_title=True,
        include_source=True,
        metadata_max_tokens=8,
    )

    prefix = result[: -len(chunk.text)]

    assert result.endswith(chunk.text)
    assert prefix.startswith("Source: linear")
    assert count_tokens(tokenizer, prefix) <= 8


def test_combined_budget_preserves_content(chunk, tokenizer):
    result = build_representation(
        chunk,
        tokenizer,
        include_title=True,
        include_source=True,
        max_input_tokens=7,
    )

    assert result.endswith(chunk.text)
    assert count_tokens(tokenizer, result, add_special_tokens=True) <= 7


def test_missing_metadata(chunk, tokenizer):
    chunk = replace(chunk, title="", source_type=" ")

    assert (
        build_representation(
            chunk,
            tokenizer,
            include_title=True,
            include_source=True,
        )
        == chunk.text
    )


def test_zero_metadata_budget(chunk, tokenizer):
    assert (
        build_representation(
            chunk,
            tokenizer,
            include_title=True,
            include_source=True,
            metadata_max_tokens=0,
        )
        == chunk.text
    )


def test_oversized_content_is_rejected(chunk, tokenizer):
    with pytest.raises(ValueError, match="Original chunk"):
        build_representation(
            chunk,
            tokenizer,
            max_input_tokens=3,
        )


def test_negative_metadata_budget_is_rejected(chunk, tokenizer):
    with pytest.raises(ValueError, match="Metadata token budget"):
        build_representation(
            chunk,
            tokenizer,
            metadata_max_tokens=-1,
        )
