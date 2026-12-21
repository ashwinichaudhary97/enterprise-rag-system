from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from enterprise_rag.evaluation.api_budget import (
    BudgetedClient,
    BudgetExceededError,
    read_records,
)


def make_client(tmp_path, budget=1.0):
    client = Mock()

    wrapper = BudgetedClient(
        client,
        ledger_path=tmp_path / "usage.jsonl",
        pricing={
            "test-model": {
                "input_price_per_million": 1.0,
                "output_price_per_million": 2.0,
            }
        },
        budget_usd=budget,
    )

    return client, wrapper


def request(wrapper):
    return wrapper.chat.completions.create(
        model="test-model",
        messages=[{"role": "user", "content": "Hello"}],
        max_completion_tokens=100,
    )


def test_usage_is_persisted(tmp_path):
    client, wrapper = make_client(tmp_path)

    client.chat.completions.create.return_value = SimpleNamespace(
        id="response-1",
        usage=SimpleNamespace(
            prompt_tokens=100,
            completion_tokens=50,
        ),
    )

    request(wrapper)

    assert wrapper.spent_usd == pytest.approx(0.0002)

    records = read_records(wrapper.ledger_path)

    assert len(records) == 2
    assert records[0]["status"] == "reserved"
    assert records[1]["status"] == "settled"

    _, resumed = make_client(tmp_path)

    assert resumed.spent_usd == pytest.approx(0.0002)


def test_budget_blocks_request(tmp_path):
    client, wrapper = make_client(tmp_path, budget=0.000001)

    with pytest.raises(BudgetExceededError):
        request(wrapper)

    client.chat.completions.create.assert_not_called()


def test_failed_request_retains_reservation(tmp_path):
    client, wrapper = make_client(tmp_path)

    client.chat.completions.create.side_effect = TimeoutError

    with pytest.raises(TimeoutError):
        request(wrapper)

    assert wrapper.spent_usd > 0

    _, resumed = make_client(tmp_path)

    assert resumed.spent_usd == wrapper.spent_usd
