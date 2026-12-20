"""Tests for structural boundary selection and chunking."""

import pytest
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace

from enterprise_rag.ingestion.boundaries import (
    choose_window_end,
    structural_boundaries,
)
from enterprise_rag.ingestion.chunking import chunk_document


@pytest.mark.parametrize(
    ("source", "text", "marker"),
    [
        (
            "gmail",
            "intro\n\nFrom: a@example.com\nTo: b@example.com\nSubject: Update\nbody",
            "From:",
        ),
        ("slack", "intro\n\nalice: update", "alice:"),
        ("fireflies", "intro\n[00:12] Alice: update", "[00:12]"),
        ("confluence", "intro\n## Summary\nbody", "## Summary"),
        ("confluence", "intro\nSummary\n-------\nbody", "Summary"),
        ("jira", "intro\ncomments:\nbody", "comments:"),
    ],
)
def test_source_boundaries(source, text, marker):
    offsets = [(i, i + 1) for i in range(len(text))]

    primary, _ = structural_boundaries(text, source, offsets)

    assert text.index(marker) in primary


def test_primary_boundary_preferred():
    assert choose_window_end(0, 100, 200, 100, 10, ([80], [95])) == 80


def test_paragraph_fallback():
    assert choose_window_end(0, 100, 200, 100, 10, ([40], [90])) == 90


def test_fixed_fallback():
    assert choose_window_end(0, 100, 200, 100, 10, ([40], [50])) == 100


def test_short_document_preserved():
    assert choose_window_end(0, 80, 80, 100, 10, ([75], [])) == 80


def test_overlap_progress():
    assert choose_window_end(0, 100, 200, 100, 90, ([80], [])) == 100


def test_source_aware_chunking_integration():
    tokenizer = Tokenizer(
        WordLevel(
            {"[UNK]": 0, "word": 1, "alice": 2, ":": 3},
            unk_token="[UNK]",
        )
    )
    tokenizer.pre_tokenizer = Whitespace()

    text = "word " * 16 + "\nalice: " + "word " * 30

    record = {
        "record_id": "record-1",
        "doc_id": "doc-1",
        "source_type": "slack",
        "title": "channel",
        "raw_content": text,
        "content": text,
    }

    options = {
        "chunk_size": 20,
        "overlap": 4,
        "max_input_tokens": 32,
    }

    fixed = chunk_document(record, tokenizer, **options)

    explicit_fixed = chunk_document(record, tokenizer, strategy="fixed", **options)

    aware = chunk_document(record, tokenizer, strategy="source_aware", **options)

    assert fixed == explicit_fixed
    assert aware != fixed
    assert aware[0].token_count == 16
    assert "alice:" not in aware[0].text
    assert "alice:" in aware[1].text
    assert all(0 < chunk.token_count <= 20 for chunk in aware)
    assert all(chunk.doc_id == "doc-1" for chunk in aware)

    assert aware == chunk_document(record, tokenizer, strategy="source_aware", **options)

    assert len({chunk.chunk_id for chunk in aware}) == len(aware)
