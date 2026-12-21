"""Persistent API usage accounting for sequential evaluation."""

import json
import math
import os
import time
from pathlib import Path
from types import SimpleNamespace
from uuid import uuid4

from enterprise_rag.generation.llm import estimate_cost


class BudgetExceededError(RuntimeError):
    """The next request exceeds the configured spending allowance."""


def append_record(path: Path, record: dict) -> None:
    """Append and flush one durable local checkpoint."""
    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, ensure_ascii=False) + "\n")
        handle.flush()
        os.fsync(handle.fileno())


def read_records(path: Path) -> list[dict]:
    if not path.exists():
        return []

    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


class BudgetedClient:
    """Wrap chat completions with conservative budget accounting."""

    def __init__(
        self,
        client,
        *,
        ledger_path: Path,
        pricing: dict,
        budget_usd: float,
        requests_per_minute: int = 10,
    ):
        if not math.isfinite(budget_usd) or budget_usd <= 0:
            raise ValueError("Budget must be finite and positive.")

        if requests_per_minute <= 0:
            raise ValueError("Request limit must be positive.")

        self.client = client
        self.ledger_path = ledger_path
        self.pricing = pricing
        self.budget_usd = budget_usd
        self.interval = 60 / requests_per_minute
        self.last_request = {}

        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self.create))

    @property
    def spent_usd(self) -> float:
        pending = {}
        settled = {}

        for row in read_records(self.ledger_path):
            request_id = row["request_id"]

            if row["status"] == "reserved":
                pending[request_id] = row["cost_usd"]
            elif row["status"] == "settled":
                settled[request_id] = row["cost_usd"]

        return sum(settled.get(request_id, amount) for request_id, amount in pending.items())

    def create(self, **kwargs):
        model = kwargs["model"]
        prices = self.pricing[model]

        # Conservative allowance based on UTF-8 message bytes.
        # This is not an exact provider tokenizer count.
        input_allowance = 256 + sum(
            len(message["content"].encode("utf-8")) + 32 for message in kwargs["messages"]
        )

        output_allowance = kwargs["max_completion_tokens"]

        reserved_cost = estimate_cost(
            input_allowance,
            output_allowance,
            **prices,
        )

        if self.spent_usd + reserved_cost > self.budget_usd:
            raise BudgetExceededError("Insufficient budget for the next request.")

        elapsed = time.monotonic() - self.last_request.get(model, float("-inf"))

        if elapsed < self.interval:
            time.sleep(self.interval - elapsed)

        request_id = str(uuid4())

        append_record(
            self.ledger_path,
            {
                "request_id": request_id,
                "model": model,
                "status": "reserved",
                "cost_usd": reserved_cost,
            },
        )

        self.last_request[model] = time.monotonic()

        # If the request fails, retain its reservation because
        # the provider may have processed and billed it.
        response = self.client.chat.completions.create(**kwargs)

        usage = response.usage

        if usage is None:
            raise RuntimeError("Missing usage; reservation retained.")

        actual_cost = estimate_cost(
            usage.prompt_tokens,
            usage.completion_tokens,
            **prices,
        )

        append_record(
            self.ledger_path,
            {
                "request_id": request_id,
                "model": model,
                "status": "settled",
                "provider_response_id": getattr(response, "id", None),
                "input_tokens": usage.prompt_tokens,
                "output_tokens": usage.completion_tokens,
                "cost_usd": actual_cost,
            },
        )

        return response
