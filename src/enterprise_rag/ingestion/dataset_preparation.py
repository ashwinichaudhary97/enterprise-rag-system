"""Verify benchmark inputs and export reproducible corpus subsets."""

import csv
import hashlib
import json
import sqlite3
from collections import Counter
from collections.abc import Iterator
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download

from enterprise_rag.ingestion.corpus_selection import CorpusSelection

DOCUMENT_COLUMNS = [
    "doc_id",
    "source_type",
    "title",
    "content",
]

EXPORT_COLUMNS = [
    "record_id",
    "doc_id",
    "source_type",
    "title",
    "raw_content",
    "content",
    "content_hash",
    "normalization_method",
    "selection_category",
]

EXPORT_SCHEMA = pa.schema([(column, pa.string()) for column in EXPORT_COLUMNS])


def sha256_file(path: Path) -> str:
    """Hash a file without loading it into memory."""
    digest = hashlib.sha256()

    with path.open("rb") as handle:
        while block := handle.read(8 * 1024 * 1024):
            digest.update(block)

    return digest.hexdigest()


def read_json(path: Path) -> dict:
    """Read a UTF-8 JSON artifact."""
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, value: dict) -> None:
    """Write a deterministic JSON artifact."""
    path.write_text(
        json.dumps(value, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def verify_file(path: Path, expected: dict) -> None:
    """Validate source file size and SHA-256."""
    if path.stat().st_size != expected["size_bytes"]:
        raise ValueError(f"File size mismatch: {path}")

    if sha256_file(path) != expected["sha256"]:
        raise ValueError(f"SHA-256 mismatch: {path}")


def resolve_source_files(
    dataset: dict,
    provenance: dict,
    source_dir: Path,
) -> dict[str, Path]:
    """Download or reuse verified pinned source files."""
    for key in ("id", "revision"):
        if dataset[key] != provenance["dataset"][key]:
            raise ValueError("Dataset provenance mismatch")

    source_dir.mkdir(parents=True, exist_ok=True)

    paths = {}

    for entry in provenance["files"]:
        filename = entry["filename"]
        path = source_dir / filename

        if not path.exists():
            path = Path(
                hf_hub_download(
                    repo_id=dataset["id"],
                    repo_type="dataset",
                    revision=dataset["revision"],
                    filename=filename,
                    local_dir=source_dir,
                )
            )

        verify_file(path, entry)
        paths[filename] = path

    return paths


def iter_documents(
    path: Path,
    batch_size: int = 4096,
) -> Iterator[dict]:
    """Read source records in bounded-memory batches."""
    parquet = pq.ParquetFile(path)

    for batch in parquet.iter_batches(
        batch_size=batch_size,
        columns=DOCUMENT_COLUMNS,
    ):
        yield from batch.to_pylist()


def load_benchmark(
    path: Path,
    split: dict,
    dataset: dict,
) -> tuple[list[dict], list[dict]]:
    """Load annotations and development-only mining questions."""
    if split["dataset"] != dataset:
        raise ValueError("Benchmark split dataset mismatch")

    questions = pq.read_table(
        path,
        columns=[
            "question_id",
            "question",
            "expected_doc_ids",
        ],
    ).to_pylist()

    by_id = {question["question_id"]: question for question in questions}

    if len(by_id) != len(questions):
        raise ValueError("Duplicate benchmark question IDs")

    dev_list = split["splits"]["dev"]
    test_list = split["splits"]["test"]

    dev_ids = set(dev_list)
    test_ids = set(test_list)

    if len(dev_ids) != len(dev_list) or len(test_ids) != len(test_list):
        raise ValueError("Duplicate IDs in benchmark split")

    if dev_ids & test_ids:
        raise ValueError("Benchmark question overlap")

    if dev_ids | test_ids != set(by_id):
        raise ValueError("Benchmark split does not cover all questions")

    def evidence_ids(ids):
        return {
            doc_id
            for question_id in ids
            for doc_id in (by_id[question_id]["expected_doc_ids"] or [])
        }

    if evidence_ids(dev_ids) & evidence_ids(test_ids):
        raise ValueError("Benchmark evidence overlap")

    annotations = [
        {
            "question_id": question["question_id"],
            "expected_doc_ids": question["expected_doc_ids"],
        }
        for question in questions
    ]

    dev_questions = [
        {
            "question_id": question_id,
            "question": by_id[question_id]["question"],
        }
        for question_id in sorted(dev_ids)
    ]

    return annotations, dev_questions


def validate_evidence_coverage(
    annotations: list[dict],
    available_doc_ids: set[str],
) -> dict:
    """Measure coverage without treating unannotated questions as failures."""
    counts = {
        "complete": 0,
        "partial": 0,
        "missing": 0,
        "no_annotated_evidence": 0,
    }

    for question in annotations:
        required = set(question["expected_doc_ids"] or [])

        if not required:
            counts["no_annotated_evidence"] += 1
        elif required <= available_doc_ids:
            counts["complete"] += 1
        elif required & available_doc_ids:
            counts["partial"] += 1
        else:
            counts["missing"] += 1

    if counts["partial"] or counts["missing"]:
        raise ValueError(f"Incomplete evidence coverage: {counts}")

    return counts


def export_corpus(
    connection: sqlite3.Connection,
    selection: CorpusSelection,
    annotations: list[dict],
    output_dir: Path,
    batch_size: int = 500,
) -> dict:
    """Export selected records and validate the exported corpus."""
    if not 1 <= batch_size <= 900:
        raise ValueError("Export batch_size must be between 1 and 900")

    output_dir.mkdir(parents=True, exist_ok=True)

    parquet_path = output_dir / "corpus.parquet"
    records_path = output_dir / "selected_records.csv"

    categories = {
        record_id: category
        for category in ("evidence", "related", "background")
        for record_id in getattr(selection, category)
    }

    ordered_ids = sorted(categories)

    if len(ordered_ids) != len(selection.record_ids):
        raise ValueError("Duplicate selected record IDs")

    source_counts = Counter()
    normalization_counts = Counter()
    category_counts = Counter()
    original_ids = set()
    exported_count = 0

    csv_columns = [
        "record_id",
        "doc_id",
        "source_type",
        "content_hash",
        "normalization_method",
        "selection_category",
    ]

    with (
        pq.ParquetWriter(
            parquet_path,
            EXPORT_SCHEMA,
            compression="zstd",
        ) as writer,
        records_path.open("w", encoding="utf-8", newline="") as handle,
    ):
        csv_writer = csv.DictWriter(
            handle,
            fieldnames=csv_columns,
        )
        csv_writer.writeheader()

        for start in range(0, len(ordered_ids), batch_size):
            ids = ordered_ids[start : start + batch_size]
            placeholders = ",".join("?" for _ in ids)

            cursor = connection.execute(
                f"""
                SELECT record_id, doc_id, source_type, title,
                       raw_content, content, content_hash,
                       normalization_method
                FROM documents
                WHERE record_id IN ({placeholders})
                ORDER BY record_id
                """,
                ids,
            )

            rows = []

            for values in cursor:
                row = dict(zip(EXPORT_COLUMNS[:-1], values, strict=True))

                category = categories[row["record_id"]]
                row["selection_category"] = category

                source_counts[row["source_type"]] += 1
                normalization_counts[row["normalization_method"]] += 1
                category_counts[category] += 1
                original_ids.add(row["doc_id"])

                csv_writer.writerow({key: row[key] for key in csv_columns})

                rows.append(row)

            if len(rows) != len(ids):
                raise RuntimeError("Selected records missing from index")

            writer.write_table(
                pa.Table.from_pylist(
                    rows,
                    schema=EXPORT_SCHEMA,
                )
            )

            exported_count += len(rows)

    if exported_count != len(ordered_ids):
        raise RuntimeError("Exported record count mismatch")

    if pq.ParquetFile(parquet_path).metadata.num_rows != exported_count:
        raise RuntimeError("Parquet row count mismatch")

    coverage = validate_evidence_coverage(annotations, original_ids)

    return {
        "records": exported_count,
        "unique_document_ids": len(original_ids),
        "source_counts": dict(source_counts),
        "normalization_counts": dict(normalization_counts),
        "category_counts": dict(category_counts),
        "evidence_coverage": coverage,
        "files": {
            path.name: {
                "size_bytes": path.stat().st_size,
                "sha256": sha256_file(path),
            }
            for path in (parquet_path, records_path)
        },
    }
