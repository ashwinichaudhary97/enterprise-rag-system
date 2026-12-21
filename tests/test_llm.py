import json
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from enterprise_rag.generation.llm import (
    InvalidGenerationError,
    create_llm_client,
    estimate_cost,
    generate_answer,
    validate_answer,
)
from enterprise_rag.ingestion.chunking import Chunk


def valid_payload():
    return {
        "answer": "Atlas launches on March 15 [S1].",
        "citations": ["S1"],
        "abstained": False,
    }


def test_valid_answer():
    result = validate_answer(json.dumps(valid_payload()), 1)

    assert result.citations == ("S1",)
    assert result.abstained is False


def test_valid_abstention():
    result = validate_answer(
        json.dumps(
            {
                "answer": "Insufficient evidence.",
                "citations": [],
                "abstained": True,
            }
        ),
        0,
    )

    assert result.abstained is True
    assert result.citations == ()


@pytest.mark.parametrize(
    "changes",
    [
        {"answer": ""},
        {"citations": ["S2"]},
        {"citations": "S1"},
        {"abstained": "false"},
        {"abstained": True},
        {"answer": "March 15 [S2]."},
        {"unexpected": "field"},
    ],
)
def test_invalid_response_contract(changes):
    payload = valid_payload()
    payload.update(changes)

    with pytest.raises(InvalidGenerationError):
        validate_answer(json.dumps(payload), 1)


@pytest.mark.parametrize("content", ["invalid json", "[]", "null", None])
def test_invalid_json(content):
    with pytest.raises(InvalidGenerationError):
        validate_answer(content, 1)


def test_missing_api_key(monkeypatch):
    monkeypatch.delenv("QUBRID_API_KEY", raising=False)

    with pytest.raises(RuntimeError, match="QUBRID_API_KEY"):
        create_llm_client()


def test_cost_estimation():
    result = estimate_cost(
        4000,
        600,
        input_price_per_million=0.025,
        output_price_per_million=0.14,
    )

    assert result == pytest.approx(0.000184)


def test_generation_with_mock_client():
    chunk = Chunk(
        chunk_id="chunk-1",
        record_id="record-1",
        doc_id="doc-1",
        source_type="slack",
        title="Atlas",
        chunk_index=0,
        text="Atlas launches on March 15.",
        token_count=10,
    )

    client = Mock()

    client.chat.completions.create.return_value = SimpleNamespace(
        model="openai/gpt-oss-120b",
        choices=[
            SimpleNamespace(
                finish_reason="stop",
                message=SimpleNamespace(content=json.dumps(valid_payload())),
            )
        ],
        usage=SimpleNamespace(
            prompt_tokens=4000,
            completion_tokens=600,
            completion_tokens_details=SimpleNamespace(reasoning_tokens=200),
        ),
    )

    result = generate_answer(client, "When does Atlas launch?", [chunk])

    assert result.answer.citations == ("S1",)
    assert result.input_tokens == 4000
    assert result.output_tokens == 600
    assert result.reasoning_tokens == 200
    assert result.estimated_cost_usd == pytest.approx(0.000184)
    assert result.latency_ms >= 0

    client.chat.completions.create.assert_called_once()


@pytest.mark.parametrize("effort", [None, "low", "medium", "high"])
def test_reasoning_effort_forwarding(effort):
    client = Mock()

    client.chat.completions.create.return_value = SimpleNamespace(
        model="openai/gpt-oss-120b",
        choices=[
            SimpleNamespace(
                finish_reason="stop",
                message=SimpleNamespace(
                    content=json.dumps(
                        {
                            "answer": "Insufficient evidence.",
                            "citations": [],
                            "abstained": True,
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

    result = generate_answer(
        client,
        "What is the launch date?",
        [],
        reasoning_effort=effort,
        max_completion_tokens=4096,
    )

    client.chat.completions.create.assert_called_once()

    kwargs = client.chat.completions.create.call_args.kwargs

    assert kwargs["max_completion_tokens"] == 4096
    assert kwargs["response_format"] == {"type": "json_object"}

    if effort is None:
        assert "reasoning_effort" not in kwargs
    else:
        assert kwargs["reasoning_effort"] == effort

    assert result.reasoning_tokens == 100
    assert result.answer.abstained is True


@pytest.mark.parametrize("effort", ["", "invalid", "HIGH", True, 1])
def test_invalid_reasoning_effort(effort):
    client = Mock()

    with pytest.raises(ValueError, match="Unsupported reasoning effort"):
        generate_answer(
            client,
            "What is the launch date?",
            [],
            reasoning_effort=effort,
        )

    client.chat.completions.create.assert_not_called()
