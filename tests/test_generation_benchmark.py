from unittest.mock import Mock

from enterprise_rag.evaluation import generation_benchmark
from enterprise_rag.evaluation.api_budget import append_record


def test_pilot_is_reproducible():
    questions = [{"question_id": str(index)} for index in range(100)]

    first = generation_benchmark.select_pilot(questions)
    second = generation_benchmark.select_pilot(questions[::-1])

    assert first == second
    assert len(first) == 20
    assert len({row["question_id"] for row in first}) == 20


def test_completed_checkpoints_skip_paid_calls(tmp_path, monkeypatch):
    key = "q1:optimized:5"

    append_record(
        tmp_path / "generations.jsonl",
        {"key": key},
    )

    append_record(
        tmp_path / "judgments.jsonl",
        {"key": key},
    )

    generate = Mock()
    judge = Mock()
    summarize = Mock(return_value=[])

    monkeypatch.setattr(generation_benchmark, "run_pipeline", generate)
    monkeypatch.setattr(generation_benchmark, "evaluate_answer", judge)
    monkeypatch.setattr(generation_benchmark, "summarize_results", summarize)

    generation_benchmark.run_generation_benchmark(
        [{"question_id": "q1", "question": "What is the recovery policy?"}],
        experiments=[("optimized", 5)],
        output_dir=tmp_path,
        qdrant_client=Mock(),
        llm_client=Mock(spent_usd=0.01),
        dense_embedder=Mock(),
        sparse_embedder=Mock(),
        tokenizer=Mock(),
        config={},
    )

    generate.assert_not_called()
    judge.assert_not_called()
    summarize.assert_called_once()


def test_failed_generation_continues_and_is_not_retried(tmp_path, monkeypatch):
    from enterprise_rag.generation.llm import InvalidGenerationError

    generate = Mock(side_effect=InvalidGenerationError("Invalid response"))
    judge = Mock()

    monkeypatch.setattr(generation_benchmark, "run_pipeline", generate)
    monkeypatch.setattr(generation_benchmark, "evaluate_answer", judge)

    kwargs = {
        "experiments": [("baseline", 10), ("optimized", 10)],
        "output_dir": tmp_path,
        "qdrant_client": Mock(),
        "llm_client": Mock(spent_usd=0.01),
        "dense_embedder": Mock(),
        "sparse_embedder": Mock(),
        "tokenizer": Mock(),
        "config": {},
    }

    questions = [{"question_id": "q1", "question": "What is the recovery policy?"}]

    generation_benchmark.run_generation_benchmark(questions, **kwargs)

    failures = generation_benchmark.load_checkpoint(tmp_path / "request_failures.jsonl")

    assert set(failures) == {"q1:baseline:10", "q1:optimized:10"}
    assert all(row["stage"] == "generation" for row in failures.values())
    assert generate.call_count == 2
    judge.assert_not_called()

    generation_benchmark.run_generation_benchmark(questions, **kwargs)

    assert generate.call_count == 2
    assert (tmp_path / "execution_status.csv").exists()


def test_budget_exhaustion_remains_fatal(tmp_path, monkeypatch):
    import pytest

    from enterprise_rag.evaluation.api_budget import BudgetExceededError

    generate = Mock(side_effect=BudgetExceededError("Budget exhausted"))

    monkeypatch.setattr(generation_benchmark, "run_pipeline", generate)

    with pytest.raises(BudgetExceededError):
        generation_benchmark.run_generation_benchmark(
            [{"question_id": "q1", "question": "What is the recovery policy?"}],
            experiments=[("baseline", 10), ("optimized", 10)],
            output_dir=tmp_path,
            qdrant_client=Mock(),
            llm_client=Mock(spent_usd=0.8),
            dense_embedder=Mock(),
            sparse_embedder=Mock(),
            tokenizer=Mock(),
            config={},
        )

    assert generate.call_count == 1
    assert not (tmp_path / "request_failures.jsonl").exists()


def test_content_safety_block_classification():
    import httpx
    from openai import BadRequestError

    response = httpx.Response(
        400,
        request=httpx.Request("POST", "https://example.com"),
    )

    blocked = BadRequestError(
        "This request was blocked by Qubrid's content safety check.",
        response=response,
        body=None,
    )

    unrelated = BadRequestError(
        "Invalid model configuration.",
        response=response,
        body=None,
    )

    assert generation_benchmark.is_recoverable_error(blocked)
    assert not generation_benchmark.is_recoverable_error(unrelated)
