"""Compare context selection strategies using cached hybrid rankings."""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from evaluate_reranking import load_candidates, load_chunks, sha256

from enterprise_rag.generation.context_builder import select_context


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifact-dir", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()

    started = time.perf_counter()

    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))

    experiment = config["experiment"]

    index, run, candidates, point_to_doc = load_candidates(args.artifact_dir, experiment)

    required_ids = {point_id for row in candidates.values() for point_id in row["candidate_ids"]}

    chunks = load_chunks(
        args.artifact_dir / "index/chunks.parquet",
        index["chunk_sha256"],
        required_ids,
        point_to_doc,
    )

    print("Artifact compatibility: PASSED")
    print("Questions:", len(candidates))
    print("Available candidate chunks:", len(chunks))

    strategies = [
        "ranked",
        "unique_document",
        "limited_repetition",
    ]

    budgets = [5, 10]
    rows = []

    for question_id, row in candidates.items():
        ranked_chunks = [chunks[point_id] for point_id in row["candidate_ids"]]

        expected = set(row["expected_doc_ids"])

        for budget in budgets:
            for strategy in strategies:
                selection_started = time.perf_counter()

                selected = select_context(
                    ranked_chunks,
                    max_chunks=budget,
                    max_tokens=budget * 384,
                    strategy=strategy,
                )

                selection_ms = (time.perf_counter() - selection_started) * 1000

                count = len(selected)

                document_ids = {chunk.doc_id for chunk in selected}

                unique_text = {chunk.text for chunk in selected}

                covered = expected.intersection(document_ids)

                rows.append(
                    {
                        "question_id": question_id,
                        "configuration": f"{strategy}_{budget}",
                        "strategy": strategy,
                        "chunk_budget": budget,
                        "content_token_budget": budget * 384,
                        "evidence_eligible": bool(expected),
                        "context_evidence_recall": (
                            len(covered) / len(expected) if expected else None
                        ),
                        "complete_evidence_coverage": (
                            float(expected.issubset(document_ids)) if expected else None
                        ),
                        "context_hit_rate": (float(bool(covered)) if expected else None),
                        "selected_chunks": count,
                        "unique_documents": len(document_ids),
                        "document_repetition_rate": (
                            1 - len(document_ids) / count if count else 0.0
                        ),
                        "exact_duplicate_rate": (1 - len(unique_text) / count if count else 0.0),
                        "context_content_tokens": sum(chunk.token_count for chunk in selected),
                        "selection_ms": selection_ms,
                        "selected_chunk_ids": json.dumps([chunk.chunk_id for chunk in selected]),
                    }
                )

    results = pd.DataFrame(rows)

    assert len(results) == len(candidates) * 6

    assert (results["context_content_tokens"] <= results["content_token_budget"]).all()

    metrics = [
        "context_evidence_recall",
        "complete_evidence_coverage",
        "context_hit_rate",
        "selected_chunks",
        "unique_documents",
        "document_repetition_rate",
        "exact_duplicate_rate",
        "context_content_tokens",
    ]

    summary = results.groupby("configuration", sort=False)[metrics].mean()

    summary["p95_selection_ms"] = results.groupby("configuration", sort=False)[
        "selection_ms"
    ].apply(lambda values: np.percentile(values, 95))

    paired = []

    eligible = results[results["evidence_eligible"]]

    for budget in budgets:
        baseline = eligible[eligible["configuration"] == f"ranked_{budget}"].set_index(
            "question_id"
        )

        for strategy in strategies:
            name = f"{strategy}_{budget}"

            group = eligible[eligible["configuration"] == name].set_index("question_id")

            delta = group["context_evidence_recall"] - baseline["context_evidence_recall"]

            paired.append(
                {
                    "configuration": name,
                    "delta_context_recall_pp": delta.mean() * 100,
                    "improved_questions": int((delta > 1e-10).sum()),
                    "degraded_questions": int((delta < -1e-10).sum()),
                    "unchanged_questions": int((delta.abs() <= 1e-10).sum()),
                }
            )

    args.output_dir.mkdir(parents=True, exist_ok=True)

    results.to_csv(args.output_dir / "per_question.csv", index=False)

    summary.to_csv(args.output_dir / "context_summary.csv")

    pd.DataFrame(paired).to_csv(args.output_dir / "paired_comparison.csv", index=False)

    filenames = [
        "per_question.csv",
        "context_summary.csv",
        "paired_comparison.csv",
    ]

    manifest = {
        "schema_version": 1,
        "status": "complete",
        "split": "dev",
        "total_questions": len(candidates),
        "eligible_questions": sum(bool(row["expected_doc_ids"]) for row in candidates.values()),
        "index_fingerprint": index["fingerprint"],
        "chunk_sha256": index["chunk_sha256"],
        "candidates_sha256": run["files"]["candidates.jsonl"],
        "benchmark_split_sha256": run["benchmark_split_sha256"],
        "fusion": {key: experiment[key] for key in ("dense_weight", "sparse_weight", "rrf_k")},
        "strategies": strategies,
        "chunk_budgets": budgets,
        "chunk_content_token_limit": 384,
        "total_seconds": time.perf_counter() - started,
        "files": {name: sha256(args.output_dir / name) for name in filenames},
    }

    (args.output_dir / "experiment_manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n",
        encoding="utf-8",
    )

    print("\n========== CONTEXT SELECTION RESULTS ==========")
    print(summary.round(4).to_string())

    print("\n========== PAIRED COMPARISON ==========")
    print(pd.DataFrame(paired).round(4).to_string(index=False))

    print("\nConfigurations:", len(summary))
    print("Evaluations:", len(results))
    print("Elapsed seconds:", round(manifest["total_seconds"], 2))
    print("Results saved:", args.output_dir)


if __name__ == "__main__":
    main()
