"""Evaluate weighted rank fusion using cached retrieval candidates."""

import argparse
import hashlib
import json
from pathlib import Path

import pandas as pd

from enterprise_rag.evaluation.metrics import evaluate_ranking
from enterprise_rag.retrieval.fusion import reciprocal_rank_fusion

CONFIGURATIONS = [
    ("dense", 1.0, 0.0),
    ("bm25", 0.0, 1.0),
    ("rrf_equal", 0.5, 0.5),
    ("rrf_25_75", 0.25, 0.75),
    ("rrf_10_90", 0.10, 0.90),
]

METRICS = [
    "recall_at_5",
    "recall_at_10",
    "mrr_at_5",
    "ndcg_at_10",
    "complete_evidence_rate_at_10",
    "retrieval_failure_rate_at_10",
]


def evaluate_cache(root: Path, output: Path) -> None:
    manifest = json.loads((root / "run_manifest.json").read_text(encoding="utf-8"))

    if manifest["status"] != "complete":
        raise ValueError("Incomplete retrieval benchmark")

    for filename, expected_hash in manifest["files"].items():
        actual_hash = hashlib.sha256((root / filename).read_bytes()).hexdigest()

        if actual_hash != expected_hash:
            raise ValueError(f"Artifact hash mismatch: {filename}")

    questions = {}

    with (root / "candidates.jsonl").open(encoding="utf-8") as file:
        for line in file:
            row = json.loads(line)
            branches = questions.setdefault(row["question_id"], {})

            if row["method"] in branches:
                raise ValueError("Duplicate cached ranking")

            branches[row["method"]] = row

    assert len(questions) == manifest["total_questions"]

    rows = []

    for question_id, branches in sorted(questions.items()):
        assert set(branches) == {"dense", "sparse"}

        dense = branches["dense"]
        sparse = branches["sparse"]

        expected = dense["expected_doc_ids"]

        assert set(expected) == set(sparse["expected_doc_ids"])

        if not expected:
            continue

        dense_hits = dense["hits"]
        sparse_hits = sparse["hits"]

        point_to_doc = {}

        for hit in dense_hits + sparse_hits:
            point_id = hit["point_id"]
            doc_id = hit["doc_id"]

            if point_id in point_to_doc:
                assert point_to_doc[point_id] == doc_id

            point_to_doc[point_id] = doc_id

        rankings = [
            [hit["point_id"] for hit in dense_hits],
            [hit["point_id"] for hit in sparse_hits],
        ]

        for name, dense_weight, sparse_weight in CONFIGURATIONS:
            fused = reciprocal_rank_fusion(
                rankings,
                weights=[dense_weight, sparse_weight],
                k=60,
            )

            doc_ids = [point_to_doc[point_id] for point_id, _ in fused]

            metrics = evaluate_ranking(doc_ids, expected)

            rows.append(
                {
                    "question_id": question_id,
                    "configuration": name,
                    "dense_weight": dense_weight,
                    "sparse_weight": sparse_weight,
                    **metrics,
                }
            )

    results = pd.DataFrame(rows)

    summary = results.groupby("configuration", sort=False)[METRICS].mean()

    baseline = pd.read_csv(root / "retrieval_summary.csv").set_index("method")

    eligible = int(baseline.loc["dense", "eligible_questions"])

    assert len(results) == eligible * len(CONFIGURATIONS)

    for name, method in [("dense", "dense"), ("bm25", "sparse")]:
        for metric in METRICS:
            assert abs(summary.loc[name, metric] - baseline.loc[method, metric]) < 1e-8

        print(f"{name} baseline reproduction: PASSED")

    summary["delta_recall_at_5_pp"] = (
        summary["recall_at_5"] - summary.loc["bm25", "recall_at_5"]
    ) * 100

    output.mkdir(parents=True, exist_ok=True)

    results.to_csv(output / "per_question.csv", index=False)
    summary.to_csv(output / "retrieval_summary.csv")

    print(summary.round(4).to_string())
    print("Evidence-bearing questions:", eligible)
    print("Results saved:", output)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)

    args = parser.parse_args()

    evaluate_cache(args.cache_dir, args.output_dir)


if __name__ == "__main__":
    main()
