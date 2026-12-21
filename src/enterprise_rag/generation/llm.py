import json
import os
import re
import time
from collections.abc import Sequence
from dataclasses import asdict, dataclass

from openai import OpenAI

from enterprise_rag.generation.prompts import (
    build_messages,
    build_refinement_messages,
)
from enterprise_rag.ingestion.chunking import Chunk


class InvalidGenerationError(ValueError):
    """The model response violates the generation contract."""


@dataclass(frozen=True)
class Answer:
    answer: str
    citations: tuple[str, ...]
    abstained: bool


@dataclass(frozen=True)
class GenerationResult:
    answer: Answer
    model: str
    latency_ms: float
    input_tokens: int
    output_tokens: int
    reasoning_tokens: int
    estimated_cost_usd: float


def validate_answer(content: str, source_count: int) -> Answer:
    """Validate the response structure and supplied citation identifiers."""
    if not isinstance(content, str):
        raise InvalidGenerationError("Response content must be a string.")

    try:
        data = json.loads(content)
    except json.JSONDecodeError as exc:
        raise InvalidGenerationError("Response is not valid JSON.") from exc

    if not isinstance(data, dict) or set(data) != {"answer", "citations", "abstained"}:
        raise InvalidGenerationError("Unexpected response structure.")

    answer = data["answer"]
    citations = data["citations"]
    abstained = data["abstained"]

    if not isinstance(answer, str) or not answer.strip():
        raise InvalidGenerationError("Answer must be a nonempty string.")

    if not isinstance(abstained, bool):
        raise InvalidGenerationError("Abstained must be a boolean.")

    if not isinstance(citations, list) or not all(isinstance(item, str) for item in citations):
        raise InvalidGenerationError("Citations must be a list of strings.")

    allowed = {f"S{i}" for i in range(1, source_count + 1)}

    if not set(citations).issubset(allowed):
        raise InvalidGenerationError("Unknown citation identifier.")

    # Inline references are authoritative. The redundant model-supplied
    # citation list may omit or repeat otherwise valid source identifiers.
    inline_citations = list(dict.fromkeys(re.findall(r"\[(S\d+)\]", answer)))

    if not set(inline_citations).issubset(allowed):
        raise InvalidGenerationError("Unknown inline citation identifier.")

    # Reject malformed citation groups rather than silently discard them.
    for group in re.findall(r"\[([^\[\]]+)\]", answer):
        if re.match(r"\s*S\d", group, flags=re.IGNORECASE) and not re.fullmatch(r"S\d+", group):
            raise InvalidGenerationError("Malformed inline citation.")

    if abstained and (inline_citations or citations):
        raise InvalidGenerationError("Abstention must not contain citations.")

    # Prefer claim-level references when present; otherwise retain
    # the validated answer-level source references supplied by the model.
    citations = inline_citations or list(dict.fromkeys(citations))

    if not abstained and not citations:
        raise InvalidGenerationError("Supported answers require citations.")

    return Answer(
        answer=answer.strip(),
        citations=tuple(citations),
        abstained=abstained,
    )


def create_llm_client(
    *,
    base_url: str = "https://api.qubrid.com/api/v1",
    timeout: float = 60.0,
    max_retries: int = 2,
) -> OpenAI:
    """Create a reusable client using environment-based credentials."""
    api_key = os.environ.get("QUBRID_API_KEY")

    if not api_key:
        raise RuntimeError("QUBRID_API_KEY is not configured.")

    return OpenAI(
        api_key=api_key,
        base_url=base_url,
        timeout=timeout,
        max_retries=max_retries,
    )


def estimate_cost(
    input_tokens: int,
    output_tokens: int,
    *,
    input_price_per_million: float,
    output_price_per_million: float,
) -> float:
    """Estimate cost using uncached input and billed output token prices."""
    return (
        input_tokens * input_price_per_million + output_tokens * output_price_per_million
    ) / 1_000_000


def generate_answer(
    client: OpenAI,
    question: str,
    context: Sequence[Chunk],
    *,
    model: str = "openai/gpt-oss-120b",
    max_completion_tokens: int = 2048,
    reasoning_effort: str | None = None,
    initial_answer: Answer | None = None,
    input_price_per_million: float = 0.025,
    output_price_per_million: float = 0.14,
) -> GenerationResult:
    """Generate and validate a grounded answer."""
    if reasoning_effort is not None and reasoning_effort not in (
        "low",
        "medium",
        "high",
    ):
        raise ValueError("Unsupported reasoning effort.")

    if initial_answer is None:
        messages = build_messages(question, context)
    else:
        messages = build_refinement_messages(
            question,
            context,
            initial_answer=asdict(initial_answer),
        )

    reasoning_options = (
        {"reasoning_effort": reasoning_effort} if reasoning_effort is not None else {}
    )

    start = time.perf_counter()

    response = client.chat.completions.create(
        model=model,
        messages=messages,
        response_format={"type": "json_object"},
        max_completion_tokens=max_completion_tokens,
        **reasoning_options,
    )

    latency_ms = (time.perf_counter() - start) * 1000

    if not response.choices:
        raise InvalidGenerationError("No completion choices returned.")

    choice = response.choices[0]

    if choice.finish_reason != "stop":
        raise InvalidGenerationError(f"Unexpected finish reason: {choice.finish_reason}")

    answer = validate_answer(choice.message.content, len(context))

    usage = response.usage

    if usage is None:
        raise InvalidGenerationError("Token usage is missing.")

    input_tokens = usage.prompt_tokens
    output_tokens = usage.completion_tokens

    details = usage.completion_tokens_details
    reasoning_tokens = getattr(details, "reasoning_tokens", 0) or 0

    cost = estimate_cost(
        input_tokens,
        output_tokens,
        input_price_per_million=input_price_per_million,
        output_price_per_million=output_price_per_million,
    )

    return GenerationResult(
        answer=answer,
        model=response.model,
        latency_ms=latency_ms,
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        reasoning_tokens=reasoning_tokens,
        estimated_cost_usd=cost,
    )
