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
        [{"question_id": "q1"}],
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
