import json

import pytest

from enterprise_rag.generation.llm import (
    InvalidGenerationError,
    validate_answer,
)


@pytest.mark.parametrize(
    "citations",
    [
        ["S1"],
        ["S1", "S2", "S3"],
        ["S2", "S1"],
        ["S1", "S1", "S2"],
        [],
    ],
)
def test_citations_derived_from_answer(citations):
    result = validate_answer(
        json.dumps(
            {
                "answer": "First fact [S1]. Second fact [S2].",
                "citations": citations,
                "abstained": False,
            }
        ),
        source_count=3,
    )

    assert result.citations == ("S1", "S2")


def test_repeated_inline_citations_are_deduplicated():
    result = validate_answer(
        json.dumps(
            {
                "answer": "First fact [S2]. Another fact [S2].",
                "citations": ["S2"],
                "abstained": False,
            }
        ),
        source_count=3,
    )

    assert result.citations == ("S2",)


@pytest.mark.parametrize(
    "answer",
    [
        "Unknown source [S9].",
        "Malformed citations [S1, S2].",
        "Malformed citations [S1 S2].",
        "No inline evidence.",
    ],
)
def test_invalid_inline_citations_rejected(answer):
    with pytest.raises(InvalidGenerationError):
        validate_answer(
            json.dumps(
                {
                    "answer": answer,
                    "citations": ["S1"],
                    "abstained": False,
                }
            ),
            source_count=3,
        )
