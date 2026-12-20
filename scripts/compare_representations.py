"""Compare independently configured retrieval representations."""

import argparse
import hashlib
import json
from itertools import product
from pathlib import Path

import pandas as pd

from enterprise_rag.evaluation.metrics import evaluate_ranking
from enterprise_rag.retrieval.fusion import reciprocal_rank_fusion

WEIGHTS = [
    ("rrf_equal", 0.50, 0.50),
    ("rrf_25_75", 0.25, 0.75),
    ("rrf_10_90", 0.10, 0.90),
]

METRICS = [
    "recall_at_5",
    "recall_at_10",
    "recall_at_50",
    "mrr_at_5",
    "mrr_at_10",
    "ndcg_at_10",
    "precision_at_5",
    "hit_rate_at_10",
    "complete_evidence_rate_at_10",
    "retrieval_failure_rate_at_10",
]


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_cache(root):
    index_path = root / "index/index_manifest.json"
    run_path = root / "retrieval/run_manifest.json"

    index = json.loads(index_path.read_text(encoding="utf-8"))
    run = json.loads(run_path.read_text(encoding="utf-8"))

    if run["status"] != "complete":
        raise ValueError("Incomplete retrieval benchmark")

    if sum(run["technical_errors"].values()):
        raise ValueError("Benchmark contains technical errors")

    if sha256(index_path) != run["index_manifest_sha256"]:
        raise ValueError("Index manifest hash mismatch")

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

    for branches in questions.values():
        assert set(branches) == {"dense", "sparse"}

    return index, run, questions


def compare(reference_root, enriched_root, output, fusion_summaries):
    roots = {
        "reference": reference_root,
        "enriched": enriched_root,
    }

    caches = {name: load_cache(root) for name, root in roots.items()}

    ref_index, ref_run, ref_questions = caches["reference"]
    new_index, new_run, new_questions = caches["enriched"]

    for field in ("chunk_sha256", "records", "chunks"):
        assert ref_index[field] == new_index[field], field

    for field in ("corpus_sha256", "embedding", "sparse", "qdrant"):
        assert ref_index["identity"][field] == new_index["identity"][field], field

    for field in (
        "split",
        "benchmark_split_sha256",
        "total_questions",
        "candidate_depth",
        "source_filter",
    ):
        assert ref_run[field] == new_run[field], field

    assert ref_run["split"] == "dev"
    assert set(ref_questions) == set(new_questions)

    print("Cache compatibility: PASSED")

    rows = []
    point_identity = {}
    eligible = 0

    for question_id in sorted(ref_questions):
        expected = set(ref_questions[question_id]["dense"]["expected_doc_ids"])

        for _, _, questions in caches.values():
            for branch in questions[question_id].values():
                assert set(branch["expected_doc_ids"]) == expected

                hits = branch["hits"]
                assert len(hits) <= ref_run["candidate_depth"]

                assert [hit["rank"] for hit in hits] == list(range(1, len(hits) + 1))

                assert len({hit["point_id"] for hit in hits}) == len(hits)

                for hit in hits:
                    point_id = hit["point_id"]

                    identity = (
                        hit["record_id"],
                        hit["doc_id"],
                        hit["source_type"],
                        hit["chunk_index"],
                    )

                    previous = point_identity.setdefault(point_id, identity)

                    assert previous == identity

        if not expected:
            continue

        eligible += 1

        for dense_rep, sparse_rep in product(roots, repeat=2):
            dense_hits = caches[dense_rep][2][question_id]["dense"]["hits"]
            sparse_hits = caches[sparse_rep][2][question_id]["sparse"]["hits"]

            rankings = [
                [hit["point_id"] for hit in dense_hits],
                [hit["point_id"] for hit in sparse_hits],
            ]

            candidate_docs = {hit["doc_id"] for hit in dense_hits + sparse_hits}

            candidate_recall = len(candidate_docs & expected) / len(expected)

            for name, dense_weight, sparse_weight in WEIGHTS:
                fused = reciprocal_rank_fusion(
                    rankings,
                    weights=[dense_weight, sparse_weight],
                    k=60,
                )

                doc_ids = [point_identity[point_id][1] for point_id, _ in fused]

                metrics = evaluate_ranking(doc_ids, expected)

                rows.append(
                    {
                        "question_id": question_id,
                        "dense_representation": dense_rep,
                        "sparse_representation": sparse_rep,
                        "configuration": name,
                        "dense_weight": dense_weight,
                        "sparse_weight": sparse_weight,
                        "candidate_union_recall": candidate_recall,
                        **metrics,
                    }
                )

    results = pd.DataFrame(rows)

    keys = [
        "dense_representation",
        "sparse_representation",
        "configuration",
    ]

    assert len(results) == eligible * 12

    summary = results.groupby(keys, sort=False)[METRICS + ["candidate_union_recall"]].mean()

    reproduction_metrics = [
        "recall_at_5",
        "recall_at_10",
        "mrr_at_5",
        "ndcg_at_10",
        "complete_evidence_rate_at_10",
        "retrieval_failure_rate_at_10",
    ]

    for representation in roots:
        previous = pd.read_csv(fusion_summaries[representation]).set_index("configuration")

        for name, _, _ in WEIGHTS:
            current = summary.loc[(representation, representation, name)]

            for metric in reproduction_metrics:
                assert abs(current[metric] - previous.loc[name, metric]) < 1e-8, (
                    representation,
                    name,
                    metric,
                )

        print(f"{representation} fusion reproduction: PASSED")

    comparisons = []

    for key, group in results.groupby(keys, sort=False):
        dense_rep, sparse_rep, name = key

        reference = results[
            (results["dense_representation"] == "reference")
            & (results["sparse_representation"] == "reference")
            & (results["configuration"] == name)
        ].set_index("question_id")

        current = group.set_index("question_id")

        delta = current["recall_at_5"] - reference["recall_at_5"]

        comparisons.append(
            {
                "dense_representation": dense_rep,
                "sparse_representation": sparse_rep,
                "configuration": name,
                "delta_recall_at_5_pp": delta.mean() * 100,
                "improved_questions": int((delta > 1e-10).sum()),
                "degraded_questions": int((delta < -1e-10).sum()),
                "unchanged_questions": int((delta.abs() <= 1e-10).sum()),
            }
        )

    paired = pd.DataFrame(comparisons)

    summary = summary.reset_index().merge(
        paired,
        on=keys,
        validate="one_to_one",
    )

    summary = summary.sort_values("recall_at_5", ascending=False)

    output.mkdir(parents=True, exist_ok=True)

    results.to_csv(output / "per_question.csv", index=False)
    summary.to_csv(output / "retrieval_summary.csv", index=False)

    manifest = {
        "schema_version": 1,
        "split": ref_run["split"],
        "benchmark_split_sha256": ref_run["benchmark_split_sha256"],
        "chunk_sha256": ref_index["chunk_sha256"],
        "candidate_depth": ref_run["candidate_depth"],
        "rrf_k": 60,
        "configurations": 12,
        "eligible_questions": eligible,
        "total_questions": ref_run["total_questions"],
        "latency_measured": False,
        "inputs": {
            name: {
                "index_fingerprint": caches[name][0]["fingerprint"],
                "run_manifest_sha256": sha256(root / "retrieval/run_manifest.json"),
                "candidates_sha256": caches[name][1]["files"]["candidates.jsonl"],
            }
            for name, root in roots.items()
        },
        "files": {
            name: sha256(output / name) for name in ("per_question.csv", "retrieval_summary.csv")
        },
    }

    (output / "experiment_manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n",
        encoding="utf-8",
    )

    display_columns = keys + [
        "recall_at_5",
        "recall_at_10",
        "mrr_at_5",
        "ndcg_at_10",
        "candidate_union_recall",
        "delta_recall_at_5_pp",
    ]

    print("\n========== RETRIEVAL COMPARISON ==========")
    print(summary[display_columns].round(4).to_string(index=False))

    print("\n========== PAIRED QUESTION COMPARISON ==========")
    print(paired.round(4).to_string(index=False))

    print("\nEvidence-eligible questions:", eligible)
    print("Configurations:", len(summary))
    print("Per-question evaluations:", len(results))
    print("Verified point identities:", len(point_identity))
    print("Results saved:", output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)

    parser.add_argument("--reference-dir", type=Path, required=True)
    parser.add_argument("--enriched-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)

    parser.add_argument("--reference-fusion-summary", type=Path, required=True)
    parser.add_argument("--enriched-fusion-summary", type=Path, required=True)

    args = parser.parse_args()

    compare(
        args.reference_dir,
        args.enriched_dir,
        args.output_dir,
        {
            "reference": args.reference_fusion_summary,
            "enriched": args.enriched_fusion_summary,
        },
    )


if __name__ == "__main__":
    main()
