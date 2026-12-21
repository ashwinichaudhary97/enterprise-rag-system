"""Resumable generation evaluation using the shared RAG pipeline."""

import random
from dataclasses import asdict
from pathlib import Path
from statistics import mean
from types import SimpleNamespace

import numpy as np
from openai import BadRequestError

from enterprise_rag.evaluation.api_budget import append_record, read_records
from enterprise_rag.evaluation.benchmark import write_csv
from enterprise_rag.evaluation.judge import InvalidJudgmentError, evaluate_answer
from enterprise_rag.generation.llm import InvalidGenerationError
from enterprise_rag.pipeline import run_pipeline


def select_pilot(questions, *, size=20, seed=42):
    ordered = sorted(questions, key=lambda row: row["question_id"])

    return sorted(
        random.Random(seed).sample(ordered, size),
        key=lambda row: row["question_id"],
    )


def load_checkpoint(path):
    records = read_records(path)
    indexed = {row["key"]: row for row in records}

    if len(indexed) != len(records):
        raise ValueError(f"Duplicate checkpoint keys: {path}")

    return indexed


def restore_for_judge(record):
    """Restore the subset of pipeline fields required by the judge."""
    result = record["result"]

    return SimpleNamespace(
        question=result["question"],
        generation=SimpleNamespace(answer=SimpleNamespace(**result["generation"]["answer"])),
        context=[
            SimpleNamespace(
                source_id=source["source_id"],
                hit=SimpleNamespace(**source["hit"]),
            )
            for source in result["context"]
        ],
    )


def is_recoverable_error(exc):
    if isinstance(exc, (InvalidGenerationError, InvalidJudgmentError)):
        return True

    return isinstance(exc, BadRequestError) and (
        exc.code == "content_blocked"
        or "blocked by qubrid's content safety check" in str(exc).lower()
    )


def record_request_failure(path, failures, key, stage, exc):
    if not is_recoverable_error(exc):
        raise exc

    record = {
        "key": key,
        "stage": stage,
        "error_type": type(exc).__name__,
        "message": str(exc),
    }
    append_record(path, record)
    failures[key] = record
    print(f"{key} | {stage} failed: {type(exc).__name__}", flush=True)


def run_generation_benchmark(
    questions,
    *,
    experiments,
    output_dir: Path,
    qdrant_client,
    llm_client,
    dense_embedder,
    sparse_embedder,
    tokenizer,
    config,
    reranker=None,
):
    output_dir.mkdir(parents=True, exist_ok=True)

    generation_path = output_dir / "generations.jsonl"
    judgment_path = output_dir / "judgments.jsonl"
    request_failure_path = output_dir / "request_failures.jsonl"
    failures = load_checkpoint(request_failure_path)

    generations = load_checkpoint(generation_path)
    judgments = load_checkpoint(judgment_path)

    for index, question in enumerate(questions, start=1):
        # Alternate experiment order to reduce systematic timing bias.
        ordered = experiments if index % 2 else experiments[::-1]

        for mode, max_chunks in ordered:
            question_id = question["question_id"]
            key = f"{question_id}:{mode}:{max_chunks}"

            if key in failures:
                continue

            if key not in generations:
                try:
                    result = run_pipeline(
                        question["question"],
                        mode=mode,
                        qdrant_client=qdrant_client,
                        llm_client=llm_client,
                        dense_embedder=dense_embedder,
                        sparse_embedder=sparse_embedder,
                        tokenizer=tokenizer,
                        config=config,
                        max_chunks=max_chunks,
                        **({"reranker": reranker} if reranker is not None else {}),
                    )
                except (BadRequestError, InvalidGenerationError) as exc:
                    record_request_failure(request_failure_path, failures, key, "generation", exc)
                    continue

                record = {
                    "key": key,
                    "question_id": question_id,
                    "question_type": question["question_type"],
                    "mode": mode,
                    "max_chunks": max_chunks,
                    "result": asdict(result),
                }

                append_record(generation_path, record)
                generations[key] = record

            if key not in judgments:
                result = restore_for_judge(generations[key])

                try:
                    evaluation = evaluate_answer(
                        llm_client,
                        result,
                        gold_answer=question["gold_answer"],
                        answer_facts=question["answer_facts"],
                        config=config["judge"],
                    )
                except (BadRequestError, InvalidJudgmentError) as exc:
                    record_request_failure(request_failure_path, failures, key, "judgment", exc)
                    continue

                judgment = evaluation.judgment

                record = {
                    "key": key,
                    "result": asdict(evaluation),
                    "fact_coverage": judgment.fact_coverage,
                    "faithfulness": judgment.faithfulness,
                    "citation_support": judgment.citation_support,
                }

                append_record(judgment_path, record)
                judgments[key] = record

            print(
                f"[{index}/{len(questions)}] {key} | Accounted cost: ${llm_client.spent_usd:.6f}",
                flush=True,
            )

    execution_rows = []

    for question in questions:
        question_id = question["question_id"]

        for mode, max_chunks in experiments:
            key = f"{question_id}:{mode}:{max_chunks}"
            failure = failures.get(key, {})

            execution_rows.append(
                {
                    "question_id": question_id,
                    "mode": mode,
                    "max_chunks": max_chunks,
                    "generation_succeeded": key in generations,
                    "judgment_succeeded": key in judgments,
                    "status": (
                        "failed"
                        if key in failures
                        else "evaluated"
                        if key in judgments
                        else "pending"
                    ),
                    "failure_stage": failure.get("stage", ""),
                    "error_type": failure.get("error_type", ""),
                    "message": failure.get("message", ""),
                }
            )

    write_csv(output_dir / "execution_status.csv", execution_rows)

    return summarize_results(
        generations,
        judgments,
        output_dir,
    )


def summarize_results(generations, judgments, output_dir):
    rows = []

    for key, record in generations.items():
        if key not in judgments:
            continue

        result = record["result"]
        generation = result["generation"]
        evaluated = judgments[key]
        judge = evaluated["result"]
        judgment = judge["judgment"]

        rows.append(
            {
                "question_id": record["question_id"],
                "question_type": record["question_type"],
                "mode": record["mode"],
                "max_chunks": record["max_chunks"],
                "correctness": judgment["correctness"],
                "fact_coverage": evaluated["fact_coverage"],
                "faithfulness": evaluated["faithfulness"],
                "citation_support": evaluated["citation_support"],
                "citation_valid": True,
                "appropriate_abstention": judgment["appropriate_abstention"],
                "abstained": generation["answer"]["abstained"],
                "context_tokens": result["context_tokens"],
                "retrieval_ms": result["retrieval"]["total_ms"],
                "generation_ms": generation["latency_ms"],
                "total_latency_ms": result["total_latency_ms"],
                "input_tokens": generation["input_tokens"],
                "output_tokens": generation["output_tokens"],
                "reasoning_tokens": generation["reasoning_tokens"],
                "judge_input_tokens": judge["input_tokens"],
                "judge_output_tokens": judge["output_tokens"],
                "generation_cost_usd": generation["estimated_cost_usd"],
                "judge_cost_usd": judge["estimated_cost_usd"],
            }
        )

    if not rows:
        return []

    write_csv(output_dir / "per_question.csv", rows)

    groups = sorted({(row["mode"], row["max_chunks"]) for row in rows})

    summary = []

    for mode, max_chunks in groups:
        selected = [row for row in rows if row["mode"] == mode and row["max_chunks"] == max_chunks]

        aggregate = {
            "mode": mode,
            "max_chunks": max_chunks,
            "evaluated_questions": len(selected),
        }

        for metric in (
            "correctness",
            "fact_coverage",
            "faithfulness",
            "citation_support",
            "citation_valid",
            "appropriate_abstention",
            "abstained",
            "context_tokens",
            "input_tokens",
            "output_tokens",
            "judge_input_tokens",
            "judge_output_tokens",
        ):
            values = [row[metric] for row in selected if row[metric] is not None]

            aggregate[metric] = mean(values) if values else None
            aggregate[f"{metric}_count"] = len(values)

        aggregate["fully_correct_rate"] = mean(row["correctness"] == 1 for row in selected)

        latencies = [row["total_latency_ms"] for row in selected]

        aggregate["p50_latency_ms"] = float(np.percentile(latencies, 50))

        aggregate["p95_latency_ms"] = float(np.percentile(latencies, 95))

        aggregate["generation_cost_usd"] = sum(row["generation_cost_usd"] for row in selected)

        aggregate["judge_cost_usd"] = sum(row["judge_cost_usd"] for row in selected)

        summary.append(aggregate)

    write_csv(output_dir / "generation_summary.csv", summary)

    return summary
