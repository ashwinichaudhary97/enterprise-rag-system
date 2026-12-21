"""Run budget-controlled generation evaluation."""

import argparse
import json
import subprocess
from pathlib import Path

import yaml

from enterprise_rag.evaluation.api_budget import (
    BudgetedClient,
    append_record,
)
from enterprise_rag.evaluation.generation_benchmark import (
    run_generation_benchmark,
    select_pilot,
)
from enterprise_rag.generation.llm import create_llm_client
from enterprise_rag.indexing.embeddings import DenseEmbedder
from enterprise_rag.indexing.qdrant_index import (
    count_points,
    create_client,
    ensure_collection,
)
from enterprise_rag.indexing.sparse_embeddings import SparseEmbedder
from enterprise_rag.ingestion.data_loader import load_questions
from enterprise_rag.ingestion.dataset_preparation import sha256_file
from enterprise_rag.ingestion.tokenizer import load_tokenizer
from enterprise_rag.retrieval.reranking import CrossEncoderReranker
from enterprise_rag.retrieval.search import search


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def read_yaml(path):
    return yaml.safe_load(Path(path).read_text(encoding="utf-8"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)

    parser.add_argument(
        "--partition",
        choices=["dev", "test"],
        required=True,
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--budget-usd", type=float, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--context-size", type=int, choices=[5, 10, 15, 20])
    parser.add_argument("--pilot-size", type=int, default=20)

    parser.add_argument(
        "--generation-config",
        type=Path,
        default=Path("configs/generation.yaml"),
    )
    parser.add_argument(
        "--split",
        type=Path,
        default=Path("data/manifests/benchmark_split.json"),
    )
    parser.add_argument(
        "--baseline-index",
        type=Path,
        default=Path("data/manifests/index_10000_manifest.json"),
    )
    parser.add_argument(
        "--optimized-index",
        type=Path,
        required=True,
    )
    parser.add_argument(
        "--optimized-verification",
        type=Path,
        required=True,
    )

    parser.add_argument(
        "--stop-after-questions",
        type=int,
        help="Process only this prefix of the selected questions.",
    )

    parser.add_argument(
        "--test-size",
        type=int,
        default=None,
        help="Randomly sample this many held-out questions using seed 42.",
    )

    parser.add_argument(
        "--mode",
        choices=["baseline", "optimized", "both"],
        default="both",
    )

    parser.add_argument(
        "--exclude-manifest",
        type=Path,
        default=None,
        help="Exclude questions from a previous held-out evaluation.",
    )

    parser.add_argument(
        "--question-ids-file",
        type=Path,
        help="Explicit question IDs for development optimization.",
    )

    args = parser.parse_args()

    if args.question_ids_file is not None and (
        args.test_size is not None or args.exclude_manifest is not None
    ):
        parser.error("Explicit question selection cannot be combined with sampling or exclusion.")

    if args.test_size is not None:
        if args.partition != "test":
            parser.error("--test-size requires --partition test.")
        if args.test_size <= 0:
            parser.error("--test-size must be positive.")

    if args.stop_after_questions is not None and args.stop_after_questions <= 0:
        parser.error("--stop-after-questions must be positive.")

    config = read_yaml(args.generation_config)
    baseline_config = read_yaml("configs/default.yaml")
    optimized_config = read_yaml("configs/optimized.yaml")

    split = read_json(args.split)
    baseline_index = read_json(args.baseline_index)
    optimized_index = read_json(args.optimized_index)
    verification = read_json(args.optimized_verification)

    corpus = read_json("data/manifests/corpus_10000_manifest.json")

    if sha256_file(args.split) != corpus["benchmark_split_sha256"]:
        raise ValueError("Benchmark split hash mismatch.")

    corpus_hash = corpus["corpus_statistics"]["files"]["corpus.parquet"]["sha256"]

    for mode, index, retrieval_config in (
        ("baseline", baseline_index, baseline_config),
        ("optimized", optimized_index, optimized_config),
    ):
        if index["collection"] != config["collections"][mode]:
            raise ValueError(f"Collection mismatch: {mode}")

        if index["identity"]["corpus_sha256"] != corpus_hash:
            raise ValueError(f"Corpus mismatch: {mode}")

        for section in ("embedding", "sparse", "chunking", "qdrant"):
            if index["identity"][section] != retrieval_config[section]:
                raise ValueError(f"Index configuration mismatch: {mode}/{section}")

    if verification["collection"] != optimized_index["collection"]:
        raise ValueError("Optimized verification mismatch.")

    if split["dataset"] != optimized_config["dataset"]:
        raise ValueError("Dataset mismatch.")

    if set(split["splits"]["dev"]) & set(split["splits"]["test"]):
        raise ValueError("Benchmark partition overlap.")

    dataset = load_questions(
        optimized_config["dataset"]["id"],
        optimized_config["dataset"]["revision"],
    )

    selected_ids = set(split["splits"][args.partition])

    if args.question_ids_file is not None:
        requested = read_json(args.question_ids_file)

        if (
            not isinstance(requested, list)
            or not requested
            or not all(isinstance(qid, str) for qid in requested)
        ):
            raise ValueError("Question IDs must be a non-empty list of strings.")

        requested_ids = set(requested)

        if len(requested_ids) != len(requested):
            raise ValueError("Duplicate requested question IDs.")

        if not requested_ids <= selected_ids:
            raise ValueError("Requested questions are outside the source partition.")

        selected_ids = requested_ids

    if args.exclude_manifest is not None:
        if args.partition != "test" or args.test_size is not None:
            parser.error("--exclude-manifest requires the full test partition.")

        previous = read_json(args.exclude_manifest)

        if previous["partition"] != "test":
            raise ValueError("Excluded manifest must use the test partition.")

        if previous["split_sha256"] != sha256_file(args.split):
            raise ValueError("Excluded manifest split mismatch.")

        excluded_ids = set(previous["question_ids"])

        if len(excluded_ids) != len(previous["question_ids"]):
            raise ValueError("Duplicate excluded question IDs.")

        if not excluded_ids or not excluded_ids <= selected_ids:
            raise ValueError("Invalid excluded question IDs.")

        selected_ids -= excluded_ids

        if not selected_ids:
            raise ValueError("No remaining held-out questions.")

        print("Excluded questions:", len(excluded_ids))
        print("Remaining questions:", len(selected_ids))

    questions = sorted(
        [dict(row) for row in dataset if row["question_id"] in selected_ids],
        key=lambda row: row["question_id"],
    )

    if (
        len(questions) != len(selected_ids)
        or {row["question_id"] for row in questions} != selected_ids
    ):
        raise ValueError("Question coverage mismatch.")

    if args.partition == "dev" and args.question_ids_file is None:
        questions = select_pilot(
            questions,
            size=args.pilot_size,
            seed=42,
        )

    if args.partition == "test" and args.test_size is not None:
        if args.test_size > len(questions):
            raise ValueError("Test sample exceeds available questions.")

        questions = select_pilot(
            questions,
            size=args.test_size,
            seed=42,
        )

    context_size = args.context_size or config["context"]["max_chunks"]

    modes = ["baseline", "optimized"] if args.mode == "both" else [args.mode]
    experiments = [(mode, context_size) for mode in modes]

    if config["context"].get("augmentation") is not None:
        if modes != ["optimized"]:
            parser.error("Context augmentation requires --mode optimized.")

        preserve = config["context"]["augmentation"]["preserve_chunks"]

        if type(preserve) is not int or not 0 < preserve < context_size:
            parser.error("Invalid preserved context size.")

        if "reranker" not in config:
            parser.error("Missing reranker configuration.")

    if subprocess.check_output(
        ["git", "status", "--porcelain"],
        text=True,
    ).strip():
        raise RuntimeError("Commit source changes before evaluation.")

    manifest = {
        "schema_version": 1,
        "partition": args.partition,
        "evaluation_purpose": (
            "development_optimization"
            if args.question_ids_file is not None or args.partition == "dev"
            else "heldout_evaluation"
        ),
        "question_ids_file_sha256": (
            sha256_file(args.question_ids_file) if args.question_ids_file is not None else None
        ),
        "question_ids": [row["question_id"] for row in questions],
        "experiments": [list(experiment) for experiment in experiments],
        "project_commit": subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            text=True,
        ).strip(),
        "lock_sha256": sha256_file(Path("uv.lock")),
        "config_sha256": sha256_file(args.generation_config),
        "split_sha256": sha256_file(args.split),
        "baseline_index_sha256": sha256_file(args.baseline_index),
        "optimized_index_sha256": sha256_file(args.optimized_index),
        "optimized_verification_sha256": sha256_file(args.optimized_verification),
        "device": args.device,
        "source_filter": None,
        "excluded_manifest_sha256": (
            sha256_file(args.exclude_manifest) if args.exclude_manifest is not None else None
        ),
    }

    args.output_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = args.output_dir / "run_manifest.json"

    if manifest_path.exists():
        if read_json(manifest_path) != manifest:
            raise ValueError("Resume configuration mismatch.")
    else:
        if any(args.output_dir.iterdir()):
            raise ValueError("Output directory has no run manifest.")

        manifest_path.write_text(
            json.dumps(manifest, indent=2) + "\n",
            encoding="utf-8",
        )

    failure_path = args.output_dir / "failures.jsonl"

    if failure_path.exists() and failure_path.stat().st_size:
        raise RuntimeError(
            "Unresolved previous failure. Review the failure log "
            "and API usage ledger before resuming."
        )

    print("Partition:", args.partition)
    print("Questions:", len(questions))
    print("Experiments:", experiments)
    print("Budget USD:", args.budget_usd)

    dense = DenseEmbedder(
        **optimized_config["embedding"],
        device=args.device,
    )

    sparse = SparseEmbedder(
        **optimized_config["sparse"],
        avg_len=optimized_index["bm25_average_length"],
    )

    embedding = optimized_config["embedding"]

    tokenizer = load_tokenizer(
        embedding["model_id"],
        embedding["revision"],
    )

    resources = verification["bm25_resources"]

    if not resources:
        raise ValueError("Missing BM25 resource provenance.")

    for resource in resources:
        path = Path(sparse.model._model_dir) / resource["path"]

        if sha256_file(path) != resource["sha256"]:
            raise ValueError("BM25 resource hash mismatch.")

    reranker = None

    if config["context"].get("augmentation") is not None:
        reranker = CrossEncoderReranker(
            **config["reranker"],
            device=args.device,
        )

    qdrant_config = optimized_config["qdrant"]

    qdrant = create_client(timeout=qdrant_config["timeout"])

    llm = None

    try:
        for mode, index in (
            ("baseline", baseline_index),
            ("optimized", optimized_index),
        ):
            collection = index["collection"]

            if not qdrant.collection_exists(collection):
                raise ValueError(f"Missing collection: {mode}")

            ensure_collection(
                qdrant,
                collection,
                dimension=embedding["dimension"],
                dense_name=qdrant_config["dense_vector_name"],
                sparse_name=qdrant_config["sparse_vector_name"],
            )

            if count_points(qdrant, collection) != index["chunks"]:
                raise ValueError(f"Point count mismatch: {mode}")

        for method in ("dense", "sparse"):
            search(
                qdrant,
                optimized_index["collection"],
                "enterprise authentication documentation",
                method=method,
                dense_embedder=dense,
                sparse_embedder=sparse,
                top_k=50,
            )

        print("Index verification and warm-up: PASSED")

        llm = create_llm_client(
            base_url=config["provider"]["base_url"],
            timeout=config["provider"]["timeout"],
            max_retries=0,
        )

        pricing = {
            config[section]["model"]: {
                key: config[section][key]
                for key in (
                    "input_price_per_million",
                    "output_price_per_million",
                )
            }
            for section in ("generation", "judge")
        }

        budgeted = BudgetedClient(
            llm,
            ledger_path=args.output_dir / "api_usage.jsonl",
            pricing=pricing,
            budget_usd=args.budget_usd,
            requests_per_minute=9,
        )

        active_questions = questions[: args.stop_after_questions]

        summary = run_generation_benchmark(
            active_questions,
            experiments=experiments,
            output_dir=args.output_dir,
            qdrant_client=qdrant,
            llm_client=budgeted,
            dense_embedder=dense,
            sparse_embedder=sparse,
            tokenizer=tokenizer,
            config=config,
            reranker=reranker,
        )

        print(json.dumps(summary, indent=2))
        print("Accounted cost USD:", budgeted.spent_usd)
        if len(active_questions) == len(questions):
            print("GENERATION EVALUATION COMPLETE")
        else:
            print("PARTIAL EVALUATION CHECKPOINT SAVED")

    except Exception as exc:
        append_record(
            args.output_dir / "failures.jsonl",
            {
                "error_type": type(exc).__name__,
                "message": str(exc),
            },
        )
        raise

    finally:
        qdrant.close()

        if llm is not None:
            llm.close()


if __name__ == "__main__":
    main()
