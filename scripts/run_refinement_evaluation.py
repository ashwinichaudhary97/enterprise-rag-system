"""Evaluate answer refinement using saved initial generations."""

import argparse
import hashlib
import json
import subprocess
import time
from copy import deepcopy
from dataclasses import asdict
from pathlib import Path

import yaml
from openai import BadRequestError

from enterprise_rag.evaluation.api_budget import (
    BudgetedClient,
    append_record,
)
from enterprise_rag.evaluation.benchmark import write_csv
from enterprise_rag.evaluation.generation_benchmark import (
    is_recoverable_error,
    load_checkpoint,
    record_request_failure,
    restore_for_judge,
    summarize_results,
)
from enterprise_rag.evaluation.judge import (
    InvalidJudgmentError,
    evaluate_answer,
)
from enterprise_rag.generation.llm import (
    InvalidGenerationError,
    create_llm_client,
    generate_answer,
    validate_answer,
)
from enterprise_rag.ingestion.chunking import Chunk, compute_chunk_id
from enterprise_rag.ingestion.data_loader import load_questions


def sha256_file(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def restore_context(result):
    chunks = []

    for index, source in enumerate(result["context"], start=1):
        if source["source_id"] != f"S{index}":
            raise ValueError("Unexpected source ordering.")

        hit = source["hit"]

        chunks.append(
            Chunk(
                chunk_id=compute_chunk_id(
                    hit["record_id"],
                    hit["chunk_index"],
                    hit["text"],
                ),
                record_id=hit["record_id"],
                doc_id=hit["doc_id"],
                source_type=hit["source_type"],
                title=hit["title"],
                chunk_index=hit["chunk_index"],
                text=hit["text"],
                token_count=source["token_count"],
            )
        )

    return chunks


def refine_record(client, original, config):
    record = deepcopy(original)
    result = record["result"]
    initial = result["generation"]
    context = restore_context(result)

    answer = validate_answer(
        json.dumps(initial["answer"]),
        len(context),
    )

    options = dict(config["generation"])
    options["max_completion_tokens"] = config["refinement"]["max_completion_tokens"]

    started = time.perf_counter()

    try:
        refined = generate_answer(
            client,
            result["question"],
            context,
            initial_answer=answer,
            **options,
        )
    except (BadRequestError, InvalidGenerationError) as exc:
        if not is_recoverable_error(exc):
            raise

        elapsed = (time.perf_counter() - started) * 1000

        record["refinement"] = {
            "status": "fallback",
            "error_type": type(exc).__name__,
            "message": str(exc),
            "latency_ms": elapsed,
        }

        initial["latency_ms"] += elapsed
        result["total_latency_ms"] += elapsed

        return record

    record["refinement"] = {
        "status": "unchanged" if refined.answer == answer else "changed",
        "result": asdict(refined),
    }

    initial["answer"] = asdict(refined.answer)

    for field in (
        "latency_ms",
        "input_tokens",
        "output_tokens",
        "reasoning_tokens",
        "estimated_cost_usd",
    ):
        initial[field] += getattr(refined, field)

    result["total_latency_ms"] += refined.latency_ms

    return record


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--initial-generations", type=Path, required=True)
    parser.add_argument("--question-ids-file", type=Path, required=True)
    parser.add_argument("--generation-config", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--budget-usd", type=float, required=True)
    parser.add_argument("--stop-after-questions", type=int, required=True)

    args = parser.parse_args()

    config = yaml.safe_load(args.generation_config.read_text())
    dataset_config = yaml.safe_load(Path("configs/optimized.yaml").read_text())["dataset"]

    ids = json.loads(args.question_ids_file.read_text())

    if not ids or len(ids) != len(set(ids)):
        raise ValueError("Invalid question identifiers.")

    if not 1 <= args.stop_after_questions <= len(ids):
        raise ValueError("Invalid stopping point.")

    if config["refinement"]["enabled"] is not True:
        raise ValueError("Refinement must be enabled.")

    originals = load_checkpoint(args.initial_generations)

    questions = {
        row["question_id"]: row
        for row in load_questions(
            dataset_config["id"],
            dataset_config["revision"],
        )
    }

    keys = [f"{qid}:optimized:15" for qid in ids]

    for qid, key in zip(ids, keys, strict=True):
        original = originals[key]

        if original["result"]["question"] != questions[qid]["question"]:
            raise ValueError(f"Question mismatch: {qid}")

        restore_context(original["result"])

    output = args.output_dir
    output.mkdir(parents=True, exist_ok=True)

    manifest = {
        "evaluation_purpose": "development_optimization",
        "experiment": "saved_answer_refinement",
        "question_ids": ids,
        "project_commit": subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            text=True,
        ).strip(),
        "config_sha256": sha256_file(args.generation_config),
        "initial_generations_sha256": sha256_file(args.initial_generations),
        "lock_sha256": sha256_file(Path("uv.lock")),
        "dataset": dataset_config,
        "budget_usd": args.budget_usd,
    }

    manifest_path = output / "run_manifest.json"

    if manifest_path.exists():
        if json.loads(manifest_path.read_text()) != manifest:
            raise ValueError("Checkpoint manifest mismatch.")
    else:
        manifest_path.write_text(json.dumps(manifest, indent=2))

    generation_path = output / "generations.jsonl"
    judgment_path = output / "judgments.jsonl"
    failure_path = output / "request_failures.jsonl"

    generations = load_checkpoint(generation_path)
    judgments = load_checkpoint(judgment_path)
    failures = load_checkpoint(failure_path)

    pricing = {
        config[section]["model"]: {
            field: config[section][field]
            for field in (
                "input_price_per_million",
                "output_price_per_million",
            )
        }
        for section in ("generation", "judge")
    }

    raw_client = create_llm_client(
        base_url=config["provider"]["base_url"],
        timeout=config["provider"]["timeout"],
        max_retries=0,
    )

    client = BudgetedClient(
        raw_client,
        ledger_path=output / "api_usage.jsonl",
        pricing=pricing,
        budget_usd=args.budget_usd,
        requests_per_minute=9,
    )

    try:
        for index, key in enumerate(
            keys[: args.stop_after_questions],
            start=1,
        ):
            if key in failures:
                continue

            if key not in generations:
                record = refine_record(client, originals[key], config)
                append_record(generation_path, record)
                generations[key] = record

            record = generations[key]
            question = questions[record["question_id"]]

            if key not in judgments:
                try:
                    evaluation = evaluate_answer(
                        client,
                        restore_for_judge(record),
                        gold_answer=question["gold_answer"],
                        answer_facts=question["answer_facts"],
                        config=config["judge"],
                    )
                except (BadRequestError, InvalidJudgmentError) as exc:
                    record_request_failure(
                        failure_path,
                        failures,
                        key,
                        "judgment",
                        exc,
                    )
                    continue

                judgment = evaluation.judgment

                evaluated = {
                    "key": key,
                    "result": asdict(evaluation),
                    "fact_coverage": judgment.fact_coverage,
                    "faithfulness": judgment.faithfulness,
                    "citation_support": judgment.citation_support,
                }

                append_record(judgment_path, evaluated)
                judgments[key] = evaluated

            print(
                f"[{index}/{args.stop_after_questions}] {key} | "
                f"{record['refinement']['status']} | "
                f"Accounted cost: ${client.spent_usd:.6f}",
                flush=True,
            )
    finally:
        execution_rows = []

        for qid, key in zip(ids, keys, strict=True):
            failure = failures.get(key, {})
            refinement = generations.get(key, {}).get("refinement", {})

            execution_rows.append(
                {
                    "question_id": qid,
                    "refinement_status": refinement.get("status", "pending"),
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
                    "refinement_error": refinement.get("message", ""),
                }
            )

        write_csv(output / "execution_status.csv", execution_rows)

        summary = summarize_results(
            generations,
            judgments,
            output,
        )

        print(json.dumps(summary, indent=2))
        print("Accounted cost USD:", client.spent_usd)

        raw_client.close()


if __name__ == "__main__":
    main()
