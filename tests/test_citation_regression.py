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


def test_observed_model_response_with_structured_citations():
    result = validate_answer(
        json.dumps(
            {
                "answer": "The smoke test reported a p99 latency of roughly 250 ms, "
                "exceeding the target of under 200 ms.",
                "citations": ["S1"],
                "abstained": False,
            }
        ),
        source_count=5,
    )

    assert result.citations == ("S1",)
    assert not result.abstained


def test_answer_without_any_citations_rejected():
    with pytest.raises(InvalidGenerationError):
        validate_answer(
            json.dumps(
                {
                    "answer": "The launch is March 15.",
                    "citations": [],
                    "abstained": False,
                }
            ),
            source_count=5,
        )


def test_structured_citations_are_deduplicated():
    result = validate_answer(
        json.dumps(
            {
                "answer": "The launch is March 15.",
                "citations": ["S1", "S1", "S2"],
                "abstained": False,
            }
        ),
        source_count=5,
    )

    assert result.citations == ("S1", "S2")
