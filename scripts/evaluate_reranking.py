"""Evaluate cross-encoder reranking using cached hybrid candidates."""

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import yaml

from enterprise_rag.evaluation.metrics import evaluate_ranking
from enterprise_rag.indexing.qdrant_index import compute_point_id
from enterprise_rag.ingestion.chunking import Chunk
from enterprise_rag.ingestion.data_loader import load_questions
from enterprise_rag.retrieval.fusion import reciprocal_rank_fusion
from enterprise_rag.retrieval.reranking import (
    CrossEncoderReranker,
    rerank_candidates,
)


def sha256(path):
    digest = hashlib.sha256()

    with path.open("rb") as file:
        for block in iter(lambda: file.read(8 * 1024 * 1024), b""):
            digest.update(block)

    return digest.hexdigest()


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def load_candidates(root, experiment):
    index_path = root / "index/index_manifest.json"
    run_path = root / "retrieval/run_manifest.json"

    index = read_json(index_path)
    run = read_json(run_path)

    if run["status"] != "complete" or run["split"] != "dev":
        raise ValueError("Expected a completed development benchmark")

    if sum(run["technical_errors"].values()):
        raise ValueError("Benchmark contains technical errors")

    if sha256(index_path) != run["index_manifest_sha256"]:
        raise ValueError("Index manifest mismatch")

    if index["fingerprint"] != run["index_fingerprint"]:
        raise ValueError("Index fingerprint mismatch")

    for name, expected in run["files"].items():
        if sha256(root / "retrieval" / name) != expected:
            raise ValueError(f"Artifact hash mismatch: {name}")

    questions = {}

    with (root / "retrieval/candidates.jsonl").open(encoding="utf-8") as file:
        for line in file:
            row = json.loads(line)

            if row["status"] != "ok":
                raise ValueError("Unsuccessful cached query")

            branches = questions.setdefault(row["question_id"], {})

            if row["method"] in branches:
                raise ValueError("Duplicate cached ranking")

            branches[row["method"]] = row

    assert len(questions) == run["total_questions"]

    prepared = {}
    point_to_doc = {}

    for question_id, branches in sorted(questions.items()):
        assert set(branches) == {"dense", "sparse"}

        dense = branches["dense"]
        sparse = branches["sparse"]

        expected = set(dense["expected_doc_ids"])

        assert expected == set(sparse["expected_doc_ids"])

        rankings = []

        for branch in (dense, sparse):
            hits = branch["hits"]

            assert len(hits) <= run["candidate_depth"]

            assert [hit["rank"] for hit in hits] == list(range(1, len(hits) + 1))

            rankings.append([hit["point_id"] for hit in hits])

            for hit in hits:
                point_id = hit["point_id"]

                previous = point_to_doc.setdefault(point_id, hit["doc_id"])

                assert previous == hit["doc_id"]

        fused = reciprocal_rank_fusion(
            rankings,
            weights=[
                experiment["dense_weight"],
                experiment["sparse_weight"],
            ],
            k=experiment["rrf_k"],
        )

        prepared[question_id] = {
            "expected_doc_ids": sorted(expected),
            "candidate_ids": [point_id for point_id, _ in fused],
        }

    return index, run, prepared, point_to_doc


def load_chunks(path, expected_hash, required_ids, point_to_doc):
    if sha256(path) != expected_hash:
        raise ValueError("Chunk artifact hash mismatch")

    chunks = {}

    columns = [
        "chunk_id",
        "record_id",
        "doc_id",
        "source_type",
        "title",
        "chunk_index",
        "text",
        "token_count",
    ]

    for batch in pq.ParquetFile(path).iter_batches(
        batch_size=4096,
        columns=columns,
    ):
        for row in batch.to_pylist():
            point_id = str(compute_point_id(row["chunk_id"]))

            if point_id not in required_ids:
                continue

            if point_id in chunks:
                raise ValueError("Duplicate chunk point identity")

            assert row["doc_id"] == point_to_doc[point_id]

            chunks[point_id] = Chunk(**row)

    if set(chunks) != required_ids:
        raise ValueError("Missing candidate chunk content")

    return chunks


def evaluate(args):
    started = time.perf_counter()

    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))

    dataset_config = yaml.safe_load(args.dataset_config.read_text(encoding="utf-8"))["dataset"]

    experiment = config["experiment"]
    depths = sorted(set(experiment["candidate_depths"]))

    if not depths or min(depths) <= 0:
        raise ValueError("Invalid reranking depths")

    max_depth = max(depths)

    index, run, candidates, point_to_doc = load_candidates(args.artifact_dir, experiment)

    if sha256(args.split) != run["benchmark_split_sha256"]:
        raise ValueError("Benchmark split hash mismatch")

    split = read_json(args.split)
    dev_ids = set(split["splits"]["dev"])

    assert set(candidates) == dev_ids

    questions = {}

    for row in load_questions(
        dataset_config["id"],
        dataset_config["revision"],
    ):
        question_id = row["question_id"]

        if question_id in dev_ids:
            assert question_id not in questions

            assert set(row["expected_doc_ids"]) == set(candidates[question_id]["expected_doc_ids"])

            questions[question_id] = row["question"]

    assert set(questions) == dev_ids

    required_ids = {
        point_id for row in candidates.values() for point_id in row["candidate_ids"][:max_depth]
    }

    chunks = load_chunks(
        args.artifact_dir / "index/chunks.parquet",
        index["chunk_sha256"],
        required_ids,
        point_to_doc,
    )

    print("Artifact and benchmark compatibility: PASSED")
    print("Development questions:", len(questions))
    print("Unique candidate chunks:", len(chunks))

    reranker = CrossEncoderReranker(
        **config["reranker"],
        device=args.device,
    )

    # Warm up model inference before recording timings.
    warmup_id = next(question_id for question_id, row in candidates.items() if row["candidate_ids"])

    warmup_chunks = [
        chunks[point_id] for point_id in candidates[warmup_id]["candidate_ids"][:max_depth]
    ]

    reranker.score(questions[warmup_id], warmup_chunks)

    print("Cross-encoder inference smoke test: PASSED")

    args.output_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    timings = []
    total_pairs = 0

    score_path = args.output_dir / "scores.jsonl"

    inference_started = time.perf_counter()

    with score_path.open("w", encoding="utf-8") as score_file:
        for position, (question_id, row) in enumerate(candidates.items(), start=1):
            candidate_ids = row["candidate_ids"]
            scored_ids = candidate_ids[:max_depth]

            candidate_chunks = [chunks[point_id] for point_id in scored_ids]

            score_started = time.perf_counter()

            scores = reranker.score(
                questions[question_id],
                candidate_chunks,
            )

            score_ms = (time.perf_counter() - score_started) * 1000

            total_pairs += len(scored_ids)

            timings.append(
                {
                    "question_id": question_id,
                    "scored_candidates": len(scored_ids),
                    "scoring_ms": score_ms,
                }
            )

            score_file.write(
                json.dumps(
                    {
                        "question_id": question_id,
                        "candidate_ids": candidate_ids,
                        "scored_ids": scored_ids,
                        "scores": scores.tolist(),
                        "scoring_ms": score_ms,
                    }
                )
                + "\n"
            )

            expected = row["expected_doc_ids"]

            rankings = {"rrf_baseline": candidate_ids}

            for depth in depths:
                rankings[f"rerank_{depth}"] = rerank_candidates(
                    candidate_ids,
                    scores,
                    depth=depth,
                )

            if expected:
                for name, ranking in rankings.items():
                    metrics = evaluate_ranking(
                        [point_to_doc[point_id] for point_id in ranking],
                        expected,
                    )

                    rows.append(
                        {
                            "question_id": question_id,
                            "configuration": name,
                            **metrics,
                        }
                    )

            if position % 25 == 0 or position == len(questions):
                score_file.flush()

                print(
                    f"Scored {position}/{len(questions)} questions; pairs={total_pairs}",
                    flush=True,
                )

    inference_seconds = time.perf_counter() - inference_started

    results = pd.DataFrame(rows)

    metric_columns = [
        name for name in results.columns if name not in {"question_id", "configuration"}
    ]

    summary = results.groupby("configuration", sort=False)[metric_columns].mean()

    # Reproduce the previously measured hybrid baseline.
    previous = pd.read_csv(args.artifact_dir / "fusion/retrieval_summary.csv").set_index(
        "configuration"
    )

    for metric in previous.columns:
        if metric in metric_columns:
            assert (
                abs(summary.loc["rrf_baseline", metric] - previous.loc["rrf_25_75", metric]) < 1e-8
            ), metric

    print("Hybrid baseline reproduction: PASSED")

    baseline = results[results["configuration"] == "rrf_baseline"].set_index("question_id")

    eligible = len(baseline)

    assert len(results) == eligible * (1 + len(depths))

    summary["delta_recall_at_5_pp"] = (
        summary["recall_at_5"] - summary.loc["rrf_baseline", "recall_at_5"]
    ) * 100

    paired = []

    for name, group in results.groupby("configuration", sort=False):
        delta = group.set_index("question_id")["recall_at_5"] - baseline["recall_at_5"]

        paired.append(
            {
                "configuration": name,
                "improved_questions": int((delta > 1e-10).sum()),
                "degraded_questions": int((delta < -1e-10).sum()),
                "unchanged_questions": int((delta.abs() <= 1e-10).sum()),
            }
        )

    latency = pd.DataFrame(timings)

    latency_summary = {
        "scored_depth": max_depth,
        "p50_scoring_ms": float(np.percentile(latency["scoring_ms"], 50)),
        "p95_scoring_ms": float(np.percentile(latency["scoring_ms"], 95)),
        "p99_scoring_ms": float(np.percentile(latency["scoring_ms"], 99)),
        "total_pairs": total_pairs,
        "evaluation_loop_seconds": inference_seconds,
        "live_retrieval_latency_measured": False,
    }

    results.to_csv(args.output_dir / "per_question.csv", index=False)

    summary.to_csv(args.output_dir / "retrieval_summary.csv")

    pd.DataFrame(paired).to_csv(
        args.output_dir / "paired_comparison.csv",
        index=False,
    )

    latency.to_csv(
        args.output_dir / "scoring_latency.csv",
        index=False,
    )

    (args.output_dir / "latency_summary.json").write_text(
        json.dumps(latency_summary, indent=2) + "\n",
        encoding="utf-8",
    )

    filenames = [
        "scores.jsonl",
        "per_question.csv",
        "retrieval_summary.csv",
        "paired_comparison.csv",
        "scoring_latency.csv",
        "latency_summary.json",
    ]

    manifest = {
        "schema_version": 1,
        "status": "complete",
        "split": "dev",
        "total_questions": len(questions),
        "eligible_questions": eligible,
        "no_annotated_evidence": len(questions) - eligible,
        "index_fingerprint": index["fingerprint"],
        "chunk_sha256": index["chunk_sha256"],
        "benchmark_split_sha256": sha256(args.split),
        "candidates_sha256": run["files"]["candidates.jsonl"],
        "configuration": config,
        "device": args.device,
        "total_seconds": time.perf_counter() - started,
        "files": {name: sha256(args.output_dir / name) for name in filenames},
    }

    (args.output_dir / "experiment_manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n",
        encoding="utf-8",
    )

    print("\n========== RETRIEVAL RESULTS ==========")
    print(summary.round(4).to_string())

    print("\n========== PAIRED COMPARISON ==========")
    print(pd.DataFrame(paired).to_string(index=False))

    print("\n========== SCORING LATENCY ==========")
    print(json.dumps(latency_summary, indent=2))

    print("\nResults saved:", args.output_dir)


def main():
    parser = argparse.ArgumentParser(description=__doc__)

    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--dataset-config", type=Path, required=True)
    parser.add_argument("--split", type=Path, required=True)
    parser.add_argument("--artifact-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", default=None)

    args = parser.parse_args()

    evaluate(args)


if __name__ == "__main__":
    main()
