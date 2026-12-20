"""Prepare and export a reproducible enterprise corpus subset."""

import argparse
import hashlib
import json
import logging
import shutil
import sqlite3
import subprocess
import sys
from contextlib import closing
from dataclasses import asdict
from importlib.metadata import version
from pathlib import Path

import yaml

from enterprise_rag.ingestion import (
    document_identity,
    lexical_index,
    normalization,
)
from enterprise_rag.ingestion.corpus_selection import (
    collect_required_ids,
    select_corpus,
)
from enterprise_rag.ingestion.dataset_preparation import (
    export_corpus,
    iter_documents,
    load_benchmark,
    read_json,
    resolve_source_files,
    sha256_file,
    write_json,
)

logger = logging.getLogger(__name__)


def builder_fingerprint() -> str:
    """Fingerprint code that determines stored document records."""
    digest = hashlib.sha256()

    for module in (
        document_identity,
        normalization,
        lexical_index,
    ):
        digest.update(Path(module.__file__).read_bytes())

    return digest.hexdigest()


def ensure_index(
    path: Path,
    documents_path: Path,
    dataset: dict,
    source_hash: str,
    batch_size: int,
) -> dict:
    """Build or reuse an index with matching provenance."""
    fingerprint = builder_fingerprint()

    expected = {
        "schema_version": lexical_index.SCHEMA_VERSION,
        "dataset_id": dataset["id"],
        "revision": dataset["revision"],
        "source_sha256": source_hash,
        "builder_fingerprint": fingerprint,
    }

    if not path.exists():
        stats = lexical_index.build_lexical_index(
            iter_documents(documents_path),
            path,
            dataset_id=dataset["id"],
            revision=dataset["revision"],
            batch_size=batch_size,
        )

        with closing(sqlite3.connect(path)) as connection, connection:
            connection.executemany(
                "INSERT INTO metadata VALUES (?, ?)",
                [
                    (key, json.dumps(expected[key]))
                    for key in (
                        "source_sha256",
                        "builder_fingerprint",
                    )
                ],
            )

        return asdict(stats)

    logger.info("Validating existing lexical index")

    with closing(sqlite3.connect(path)) as connection:
        metadata = {
            key: json.loads(value)
            for key, value in connection.execute("SELECT key, value FROM metadata")
        }

        for key, value in expected.items():
            if metadata.get(key) != value:
                raise ValueError(f"Existing index provenance mismatch: {key}")

        count = connection.execute("SELECT COUNT(*) FROM documents").fetchone()[0]

        if count != metadata["statistics"]["indexed_count"]:
            raise ValueError("Existing index record count mismatch")

    return metadata["statistics"]


def main() -> None:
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
        "--provenance",
        type=Path,
        default=Path("results/eda/dataset_provenance.json"),
    )
    parser.add_argument("--source-dir", type=Path, required=True)
    parser.add_argument("--database", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)

    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
    )

    if args.output_dir.exists():
        raise FileExistsError(f"Output directory already exists: {args.output_dir}")

    temporary_dir = args.output_dir.with_name(args.output_dir.name + ".building")

    if temporary_dir.exists():
        raise FileExistsError(f"Unfinished output exists: {temporary_dir}")

    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))

    dataset = config["dataset"]
    corpus = config["corpus"]
    provenance = read_json(args.provenance)
    split = read_json(args.split)

    logger.info("Resolving and verifying source files")

    paths = resolve_source_files(
        dataset,
        provenance,
        args.source_dir,
    )

    documents_path = paths["data/documents/test.parquet"]
    questions_path = paths["data/questions/test.parquet"]

    annotations, dev_questions = load_benchmark(
        questions_path,
        split,
        dataset,
    )

    required_ids = collect_required_ids(annotations)

    source_hash = next(
        entry["sha256"]
        for entry in provenance["files"]
        if entry["filename"] == "data/documents/test.parquet"
    )

    logger.info("Preparing lexical index")

    index_stats = ensure_index(
        args.database,
        documents_path,
        dataset,
        source_hash,
        corpus["lexical_index"]["batch_size"],
    )

    logger.info(
        "Index statistics: %s",
        json.dumps(index_stats, sort_keys=True),
    )

    expected_rows = provenance["parquet_metadata"]["documents"]["rows"]

    if index_stats["scanned_count"] != expected_rows:
        raise ValueError("Source row count mismatch")

    temporary_dir.mkdir(parents=True)

    try:
        with closing(
            sqlite3.connect(
                args.database.resolve().as_uri() + "?mode=ro",
                uri=True,
            )
        ) as connection:
            logger.info("Selecting evidence-aware corpus")

            selection = select_corpus(
                connection,
                required_ids,
                dev_questions,
                corpus_size=corpus["size"],
                related_count=corpus["related_count"],
                seed=corpus["seed"],
                **corpus["mining"],
            )

            logger.info("Exporting selected records")

            export_stats = export_corpus(
                connection,
                selection,
                annotations,
                temporary_dir,
            )

        commit = subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            text=True,
        ).strip()

        manifest = {
            "schema_version": 1,
            "dataset": dataset,
            "project_commit": commit,
            "source_files": provenance["files"],
            "benchmark_split_sha256": sha256_file(args.split),
            "configuration": corpus,
            "benchmark": {
                "total_questions": len(annotations),
                "dev_questions": len(dev_questions),
                "test_questions": len(annotations) - len(dev_questions),
                "required_document_ids": len(required_ids),
            },
            "index_statistics": index_stats,
            "corpus_statistics": export_stats,
            "environment": {
                "python": sys.version.split()[0],
                "sqlite": sqlite3.sqlite_version,
                "pyarrow": version("pyarrow"),
                "huggingface_hub": version("huggingface-hub"),
                "scikit_learn": version("scikit-learn"),
            },
        }

        write_json(
            temporary_dir / "corpus_manifest.json",
            manifest,
        )

        temporary_dir.rename(args.output_dir)

    except BaseException:
        shutil.rmtree(temporary_dir, ignore_errors=True)
        raise

    logger.info(
        "Corpus preparation complete: %s",
        args.output_dir,
    )

    print(json.dumps(export_stats, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
