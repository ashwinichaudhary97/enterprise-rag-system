"""Execute and summarize independent retrieval benchmarks."""

import csv
import json
import time
from pathlib import Path

from enterprise_rag.evaluation.metrics import (
    aggregate_metrics,
    evaluate_ranking,
    summarize_latency,
    unique_document_ranking,
)
from enterprise_rag.retrieval.hybrid import hybrid_search
from enterprise_rag.retrieval.search import search


def write_csv(path, rows):
    """Persist tabular benchmark results."""
    if not rows:
        raise ValueError("Cannot write empty result table")

    fields = list(dict.fromkeys(key for row in rows for key in row))

    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def run_benchmark(
    questions,
    client,
    collection_name,
    dense_embedder,
    sparse_embedder,
    output_dir,
    *,
    top_k=50,
    dense_name="dense",
    sparse_name="sparse",
    methods=("dense", "sparse"),
    fusion=None,
):
    """Run both branches and persist candidate rankings."""
    questions = list(questions)

    if not questions:
        raise ValueError("Benchmark questions cannot be empty")

    question_ids = [question["question_id"] for question in questions]

    if len(set(question_ids)) != len(question_ids):
        raise ValueError("Duplicate benchmark question IDs")

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=False)

    methods = tuple(methods)

    if not methods or len(set(methods)) != len(methods):
        raise ValueError("Invalid benchmark methods")

    if not set(methods).issubset({"dense", "sparse", "hybrid"}):
        raise ValueError("Unsupported benchmark method")

    fusion = fusion or {}
    metric_rows = {method: [] for method in methods}
    latencies = {method: [] for method in methods}
    errors = {method: 0 for method in methods}
    per_question = []

    started = time.perf_counter()

    with (output_dir / "candidates.jsonl").open("w", encoding="utf-8") as cache:
        for index, question in enumerate(questions, start=1):
            question_id = question["question_id"]
            expected = question["expected_doc_ids"]

            # Alternate execution order to reduce systematic order bias.
            order = methods if index % 2 else methods[::-1]

            for method in order:
                row = {
                    "question_id": question_id,
                    "question_type": question["question_type"],
                    "method": method,
                    "expected_documents": len(set(expected)),
                }

                candidate = {
                    "question_id": question_id,
                    "method": method,
                    "expected_doc_ids": expected,
                }

                try:
                    common = {
                        "dense_embedder": dense_embedder,
                        "sparse_embedder": sparse_embedder,
                        "top_k": top_k,
                        "dense_name": dense_name,
                        "sparse_name": sparse_name,
                    }

                    if method == "hybrid":
                        result = hybrid_search(
                            client,
                            collection_name,
                            question["question"],
                            **common,
                            **fusion,
                        )
                    else:
                        result = search(
                            client,
                            collection_name,
                            question["question"],
                            method=method,
                            **common,
                        )

                    ranking = unique_document_ranking(hit.doc_id for hit in result.hits)

                    metrics = evaluate_ranking(ranking, expected)

                    row.update(
                        {
                            "status": "ok",
                            "retrieved_chunks": len(result.hits),
                            "unique_documents": len(ranking),
                            "encoding_ms": result.encoding_ms,
                            "search_ms": result.search_ms,
                            "total_ms": result.total_ms,
                        }
                    )

                    candidate.update(
                        {
                            "status": "ok",
                            "encoding_ms": result.encoding_ms,
                            "search_ms": result.search_ms,
                            "total_ms": result.total_ms,
                            "hits": [
                                {
                                    "point_id": hit.point_id,
                                    "record_id": hit.record_id,
                                    "doc_id": hit.doc_id,
                                    "source_type": hit.source_type,
                                    "chunk_index": hit.chunk_index,
                                    "rank": hit.rank,
                                    "score": hit.score,
                                }
                                for hit in result.hits
                            ],
                        }
                    )

                    if method == "hybrid":
                        row["fusion_ms"] = result.fusion_ms
                        candidate["fusion_ms"] = result.fusion_ms

                    latencies[method].append(result.total_ms)

                    if metrics is not None:
                        metric_rows[method].append(metrics)
                        row.update(metrics)

                # Record individual query failures without losing the run.
                except Exception as exc:  # noqa: BLE001
                    errors[method] += 1

                    row.update(
                        {
                            "status": "error",
                            "error_type": type(exc).__name__,
                        }
                    )

                    candidate.update(
                        {
                            "status": "error",
                            "error_type": type(exc).__name__,
                        }
                    )

                    print(
                        f"Retrieval error: {question_id} {method} {type(exc).__name__}",
                        flush=True,
                    )

                per_question.append(row)

                cache.write(json.dumps(candidate, ensure_ascii=False) + "\n")
                cache.flush()

            if index % 25 == 0 or index == len(questions):
                elapsed = time.perf_counter() - started

                print(
                    f"Evaluated {index}/{len(questions)} questions "
                    f"in {elapsed:.1f}s; "
                    f"errors={sum(errors.values())}",
                    flush=True,
                )

    write_csv(
        output_dir / "per_question.csv",
        per_question,
    )

    summaries = []

    for method in methods:
        summary = {
            "method": method,
            "total_questions": len(questions),
            "successful_queries": len(latencies[method]),
            "technical_errors": errors[method],
            "eligible_questions": len(metric_rows[method]),
            "no_annotated_evidence": sum(
                not question["expected_doc_ids"] for question in questions
            ),
        }

        if metric_rows[method]:
            summary.update(aggregate_metrics(metric_rows[method]))

        if latencies[method]:
            summary.update(summarize_latency(latencies[method]))

        summaries.append(summary)

    write_csv(
        output_dir / "retrieval_summary.csv",
        summaries,
    )

    return {
        "status": ("complete" if not sum(errors.values()) else "incomplete"),
        "total_questions": len(questions),
        "candidate_depth": top_k,
        "technical_errors": errors,
        "elapsed_seconds": round(time.perf_counter() - started, 2),
        "summaries": summaries,
    }
