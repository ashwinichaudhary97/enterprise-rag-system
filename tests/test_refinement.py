import json
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from enterprise_rag.generation.llm import (
    Answer,
    InvalidGenerationError,
    generate_answer,
)
from enterprise_rag.generation.prompts import (
    build_messages,
    build_refinement_messages,
)
from enterprise_rag.ingestion.chunking import Chunk


def example_chunk():
    return Chunk(
        chunk_id="chunk-1",
        record_id="record-1",
        doc_id="doc-1",
        source_type="slack",
        title="Atlas",
        chunk_index=0,
        text="Atlas launches March 15.",
        token_count=10,
    )


def test_refinement_preserves_evidence():
    context = [example_chunk()]
    initial = {
        "answer": "Atlas launches in March.",
        "citations": ["S1"],
        "abstained": False,
    }

    original = json.loads(build_messages("When does Atlas launch?", context)[1]["content"])

    messages = build_refinement_messages(
        "When does Atlas launch?",
        context,
        initial_answer=initial,
    )

    payload = json.loads(messages[1]["content"])

    assert payload.pop("initial_answer") == initial
    assert payload == original
    assert set(original) == {"question", "evidence"}
    assert "The initial answer is not evidence." in messages[0]["content"]


@pytest.mark.parametrize("valid_citation", [True, False])
def test_refinement_generation_contract(valid_citation):
    client = Mock()

    citation = "S1" if valid_citation else "S2"

    client.chat.completions.create.return_value = SimpleNamespace(
        model="openai/gpt-oss-120b",
        choices=[
            SimpleNamespace(
                finish_reason="stop",
                message=SimpleNamespace(
                    content=json.dumps(
                        {
                            "answer": "Atlas launches March 15.",
                            "citations": [citation],
                            "abstained": False,
                        }
                    )
                ),
            )
        ],
        usage=SimpleNamespace(
            prompt_tokens=100,
            completion_tokens=200,
            completion_tokens_details=SimpleNamespace(reasoning_tokens=100),
        ),
    )

    initial = Answer(
        answer="Atlas launches in March.",
        citations=("S1",),
        abstained=False,
    )

    def refine():
        return generate_answer(
            client,
            "When does Atlas launch?",
            [example_chunk()],
            initial_answer=initial,
        )

    if valid_citation:
        result = refine()
        assert result.answer.answer == "Atlas launches March 15."
        assert result.answer.citations == ("S1",)
    else:
        with pytest.raises(InvalidGenerationError):
            refine()

    client.chat.completions.create.assert_called_once()

    payload = json.loads(client.chat.completions.create.call_args.kwargs["messages"][1]["content"])

    assert payload["initial_answer"]["answer"] == initial.answer
    assert payload["evidence"][0]["source_id"] == "S1"
