"""Evaluate retrieval on an explicitly selected benchmark split."""

import argparse
import json
import subprocess
from pathlib import Path

import yaml

from enterprise_rag.evaluation.benchmark import run_benchmark
from enterprise_rag.indexing.embeddings import DenseEmbedder
from enterprise_rag.indexing.qdrant_index import (
    count_points,
    create_client,
    ensure_collection,
)
from enterprise_rag.indexing.sparse_embeddings import SparseEmbedder
from enterprise_rag.ingestion.data_loader import load_questions
from enterprise_rag.ingestion.dataset_preparation import sha256_file
from enterprise_rag.retrieval.search import search


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)

    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/default.yaml"),
    )
    parser.add_argument(
        "--split",
        type=Path,
        default=Path("data/manifests/benchmark_split.json"),
    )
    parser.add_argument(
        "--index-manifest",
        type=Path,
        default=Path("data/manifests/index_10000_manifest.json"),
    )
    parser.add_argument(
        "--index-verification",
        type=Path,
        default=Path("data/manifests/index_10000_verification.json"),
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--top-k", type=int, default=50)

    parser.add_argument("--partition", choices=["dev", "test"], default="dev")
    parser.add_argument(
        "--methods",
        nargs="+",
        choices=["dense", "sparse", "hybrid"],
        default=["dense", "sparse"],
    )

    args = parser.parse_args()

    if args.top_k < 50:
        raise ValueError("Candidate depth must support Recall@50")

    if args.output_dir.exists():
        raise FileExistsError(args.output_dir)

    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))

    retrieval = config.get("retrieval", {})

    if "hybrid" in args.methods and retrieval["candidate_depth"] != args.top_k:
        raise ValueError("Candidate depth configuration mismatch")

    fusion = {
        key: retrieval[key]
        for key in ("dense_weight", "sparse_weight", "rrf_k")
        if key in retrieval
    }

    split = read_json(args.split)
    index = read_json(args.index_manifest)
    verification = read_json(args.index_verification)

    identity = index["identity"]

    for section in ("embedding", "sparse", "chunking", "qdrant"):
        if config[section] != identity[section]:
            raise ValueError(f"Index configuration mismatch: {section}")

    if index["records"] != config["corpus"]["size"]:
        raise ValueError("Index corpus size mismatch")

    if verification["collection"] != index["collection"]:
        raise ValueError("Index verification mismatch")

    if split["dataset"] != config["dataset"]:
        raise ValueError("Benchmark dataset mismatch")

    corpus_manifest_path = Path(f"data/manifests/corpus_{index['records']}_manifest.json")

    corpus_manifest = read_json(corpus_manifest_path)

    if sha256_file(args.split) != (corpus_manifest["benchmark_split_sha256"]):
        raise ValueError("Benchmark split hash mismatch")

    corpus_hash = corpus_manifest["corpus_statistics"]["files"]["corpus.parquet"]["sha256"]

    if corpus_hash != identity["corpus_sha256"]:
        raise ValueError("Index corpus hash mismatch")

    dataset = load_questions(
        config["dataset"]["id"],
        config["dataset"]["revision"],
    )

    dev_ids = set(split["splits"]["dev"])
    test_ids = set(split["splits"]["test"])

    if dev_ids.intersection(test_ids):
        raise ValueError("Development/test overlap")

    selected_ids = dev_ids if args.partition == "dev" else test_ids

    questions = sorted(
        (
            {
                "question_id": row["question_id"],
                "question_type": row["question_type"],
                "question": row["question"],
                "expected_doc_ids": row["expected_doc_ids"],
            }
            for row in dataset
            if row["question_id"] in selected_ids
        ),
        key=lambda row: row["question_id"],
    )

    if {row["question_id"] for row in questions} != selected_ids:
        raise ValueError("Selected question coverage mismatch")

    if len(questions) != len(selected_ids):
        raise ValueError("Duplicate selected questions")

    print("Benchmark partition:", args.partition)
    print("Selected questions:", len(questions))
    print("Excluded questions:", len(dev_ids | test_ids) - len(questions))

    dense = DenseEmbedder(
        **config["embedding"],
        device=args.device,
    )

    sparse = SparseEmbedder(
        **config["sparse"],
        avg_len=index["bm25_average_length"],
    )

    model_path = Path(sparse.model._model_dir)

    resources = verification["bm25_resources"]

    if not resources:
        raise ValueError("Missing BM25 resource provenance")

    for resource in resources:
        path = model_path / resource["path"]

        if sha256_file(path) != resource["sha256"]:
            raise ValueError(f"BM25 resource mismatch: {resource['path']}")

    print("BM25 resource verification: PASSED")

    qdrant = config["qdrant"]
    collection = index["collection"]

    client = create_client(timeout=qdrant["timeout"])

    try:
        if not client.collection_exists(collection):
            raise ValueError("Benchmark collection not found")

        ensure_collection(
            client,
            collection,
            dimension=config["embedding"]["dimension"],
            dense_name=qdrant["dense_vector_name"],
            sparse_name=qdrant["sparse_vector_name"],
        )

        if count_points(client, collection) != index["chunks"]:
            raise ValueError("Index point count mismatch")

        print("Index verification: PASSED")

        # Warm up both branches without using benchmark questions.
        for method in ("dense", "sparse"):
            search(
                client,
                collection,
                "enterprise authentication documentation",
                method=method,
                dense_embedder=dense,
                sparse_embedder=sparse,
                top_k=args.top_k,
                dense_name=qdrant["dense_vector_name"],
                sparse_name=qdrant["sparse_vector_name"],
            )

        print("Retrieval warm-up: PASSED")

        result = run_benchmark(
            questions,
            client,
            collection,
            dense,
            sparse,
            args.output_dir,
            top_k=args.top_k,
            dense_name=qdrant["dense_vector_name"],
            sparse_name=qdrant["sparse_vector_name"],
            methods=args.methods,
            fusion=fusion,
        )

        manifest = {
            "schema_version": 1,
            "split": args.partition,
            "methods": args.methods,
            "fusion": fusion if "hybrid" in args.methods else None,
            "config_sha256": sha256_file(args.config),
            "project_commit": subprocess.check_output(
                ["git", "rev-parse", "HEAD"],
                text=True,
            ).strip(),
            "lock_sha256": sha256_file(Path("uv.lock")),
            "benchmark_split_sha256": sha256_file(args.split),
            "index_manifest_sha256": sha256_file(args.index_manifest),
            "index_fingerprint": index["fingerprint"],
            "collection": collection,
            "device": args.device,
            "source_filter": None,
            "files": {
                name: sha256_file(args.output_dir / name)
                for name in (
                    "candidates.jsonl",
                    "per_question.csv",
                    "retrieval_summary.csv",
                )
            },
            **result,
        }

        (args.output_dir / "run_manifest.json").write_text(
            json.dumps(manifest, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )

        print(json.dumps(manifest, indent=2))

        if result["status"] != "complete":
            raise RuntimeError("Benchmark contains unresolved technical errors")

        print("Retrieval benchmark: PASSED")

    finally:
        client.close()


if __name__ == "__main__":
    main()
