"""Tests for boundary refinements and chunk identity."""

import pytest

from enterprise_rag.ingestion.boundaries import (
    choose_window_end,
    fenced_ranges,
    structural_boundaries,
)
from enterprise_rag.ingestion.chunking import compute_chunk_id


@pytest.mark.parametrize(
    ("source", "opening", "inside", "outside"),
    [
        ("slack", "alice: ", "fake_user: output", "bob: update"),
        ("github", "", "## Fake heading", "## Real heading"),
    ],
)
def test_ignore_boundaries_inside_fences(source, opening, inside, outside):
    fence = chr(96) * 3

    text = f"intro\n{opening}{fence}\n{inside}\n\nmore code\n{fence}\n{outside}\nbody"

    offsets = [(i, i + 1) for i in range(len(text))]

    primary, secondary = structural_boundaries(text, source, offsets)

    assert text.index(inside) not in primary
    assert text.index(outside) in primary

    start, end = fenced_ranges(text)[0]

    assert not any(start < position < end for position in secondary)


def test_unclosed_fence():
    text = "intro\n" + chr(96) * 3 + "\ncode"

    assert fenced_ranges(text) == [(6, len(text))]


def test_tilde_fence():
    text = "intro\n~~~python\ncode\n~~~\nend"

    assert fenced_ranges(text) == [(6, text.rindex("~~~") + 3)]


def test_configurable_threshold():
    boundaries = ([60], [])

    assert choose_window_end(0, 100, 200, 100, 10, boundaries, 0.75) == 100

    assert choose_window_end(0, 100, 200, 100, 10, boundaries, 0.50) == 60


@pytest.mark.parametrize("fraction", [0, -0.5, 1.1, float("nan")])
def test_invalid_threshold(fraction):
    with pytest.raises(ValueError, match="boundary fraction"):
        choose_window_end(0, 100, 200, 100, 10, ([], []), fraction)


def test_chunk_identity_properties():
    original = compute_chunk_id("record-1", 0, "text")

    assert original == compute_chunk_id("record-1", 0, "text")

    assert original != compute_chunk_id("record-1", 0, "changed")
    assert original != compute_chunk_id("record-1", 1, "text")
    assert original != compute_chunk_id("record-2", 0, "text")
