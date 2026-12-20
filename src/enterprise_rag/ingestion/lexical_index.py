"""Build a persistent full-corpus SQLite lexical index."""

import json
import logging
import sqlite3
from collections.abc import Iterable
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from enterprise_rag.ingestion.document_identity import (
    compute_content_hash,
    compute_record_id,
)
from enterprise_rag.ingestion.normalization import normalize_content

logger = logging.getLogger(__name__)

SCHEMA_VERSION = 1


@dataclass
class IndexBuildStats:
    """Measured statistics from a completed index build."""

    scanned_count: int
    indexed_count: int
    duplicate_count: int
    invalid_count: int
    unique_document_ids: int
    conflicting_ids: int
    source_counts: dict[str, int]
    normalization_counts: dict[str, int]


def initialize_database(connection: sqlite3.Connection) -> None:
    """Create document and provenance tables."""
    connection.executescript("""
        CREATE TABLE documents (
            rowid INTEGER PRIMARY KEY,
            record_id TEXT NOT NULL UNIQUE,
            doc_id TEXT NOT NULL,
            source_type TEXT NOT NULL,
            title TEXT NOT NULL,
            raw_content TEXT NOT NULL,
            content TEXT NOT NULL,
            content_hash TEXT NOT NULL,
            normalization_method TEXT NOT NULL
        );

        CREATE TABLE metadata (
            key TEXT PRIMARY KEY,
            value TEXT NOT NULL
        );
    """)


def prepare_record(document: dict[str, Any]) -> tuple[str, ...] | None:
    """Validate and prepare a raw document for indexing."""
    doc_id = document.get("doc_id")
    source = document.get("source_type")
    title = document.get("title")
    raw_content = document.get("content")

    if not all(isinstance(value, str) and value.strip() for value in (doc_id, source, raw_content)):
        return None

    if title is None:
        title = ""

    if not isinstance(title, str):
        return None

    record_id = compute_record_id(doc_id, source, title, raw_content)

    content_hash = compute_content_hash(raw_content)

    content, method = normalize_content(source, raw_content)

    return (
        record_id,
        doc_id,
        source,
        title,
        raw_content,
        content,
        content_hash,
        method,
    )


def insert_batch(
    connection: sqlite3.Connection,
    records: list[tuple[str, ...]],
) -> int:
    """Insert distinct records and return the inserted count."""
    before = connection.total_changes

    with connection:
        connection.executemany(
            """
            INSERT INTO documents (
                record_id, doc_id, source_type, title,
                raw_content, content, content_hash,
                normalization_method
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(record_id) DO NOTHING
            """,
            records,
        )

    return connection.total_changes - before


def build_fts_index(connection: sqlite3.Connection) -> None:
    """Create and verify the external-content FTS5 index."""
    with connection:
        connection.execute("CREATE INDEX documents_doc_id ON documents(doc_id)")

        connection.execute("""
            CREATE VIRTUAL TABLE documents_fts USING fts5(
                title,
                content,
                content='documents',
                content_rowid='rowid',
                tokenize='unicode61'
            )
        """)

        connection.execute("""
            INSERT INTO documents_fts(documents_fts)
            VALUES ('rebuild')
        """)

        connection.execute("""
            INSERT INTO documents_fts(documents_fts, rank)
            VALUES ('integrity-check', 1)
        """)


def collect_statistics(
    connection: sqlite3.Connection,
    scanned_count: int,
    invalid_count: int,
    duplicate_count: int,
) -> IndexBuildStats:
    """Calculate statistics from the actual stored records."""
    indexed_count, unique_document_ids = connection.execute(
        "SELECT COUNT(*), COUNT(DISTINCT doc_id) FROM documents"
    ).fetchone()

    conflicting_ids = connection.execute("""
        SELECT COUNT(*) FROM (
            SELECT doc_id
            FROM documents
            GROUP BY doc_id
            HAVING COUNT(*) > 1
        )
    """).fetchone()[0]

    source_counts = dict(
        connection.execute("""
        SELECT source_type, COUNT(*)
        FROM documents
        GROUP BY source_type
        ORDER BY source_type
    """)
    )

    normalization_counts = dict(
        connection.execute("""
        SELECT normalization_method, COUNT(*)
        FROM documents
        GROUP BY normalization_method
        ORDER BY normalization_method
    """)
    )

    if indexed_count == 0:
        raise ValueError("Cannot publish an empty lexical index")

    if scanned_count != indexed_count + invalid_count + duplicate_count:
        raise RuntimeError("Index build counts do not reconcile")

    return IndexBuildStats(
        scanned_count=scanned_count,
        indexed_count=indexed_count,
        duplicate_count=duplicate_count,
        invalid_count=invalid_count,
        unique_document_ids=unique_document_ids,
        conflicting_ids=conflicting_ids,
        source_counts=source_counts,
        normalization_counts=normalization_counts,
    )


def build_lexical_index(
    documents: Iterable[dict[str, Any]],
    database_path: Path,
    *,
    dataset_id: str,
    revision: str,
    batch_size: int = 1000,
) -> IndexBuildStats:
    """Build and atomically publish a complete lexical index."""
    if batch_size <= 0:
        raise ValueError("batch_size must be positive")

    database_path = Path(database_path)
    database_path.parent.mkdir(parents=True, exist_ok=True)

    temporary_path = database_path.with_name(database_path.name + ".building")

    if database_path.exists() or temporary_path.exists():
        raise FileExistsError("Database or unfinished build already exists")

    scanned_count = 0
    invalid_count = 0
    duplicate_count = 0
    batch = []

    connection = None

    try:
        connection = sqlite3.connect(temporary_path)

        initialize_database(connection)

        for document in documents:
            scanned_count += 1
            record = prepare_record(document)

            if record is None:
                invalid_count += 1
            else:
                batch.append(record)

            if len(batch) >= batch_size:
                inserted = insert_batch(connection, batch)
                duplicate_count += len(batch) - inserted
                batch.clear()

            if scanned_count % 50_000 == 0:
                logger.info("Scanned %s document records", scanned_count)

        if batch:
            inserted = insert_batch(connection, batch)
            duplicate_count += len(batch) - inserted

        stats = collect_statistics(
            connection,
            scanned_count,
            invalid_count,
            duplicate_count,
        )

        logger.info("Building FTS5 index")
        build_fts_index(connection)

        metadata = {
            "schema_version": SCHEMA_VERSION,
            "dataset_id": dataset_id,
            "revision": revision,
            "statistics": asdict(stats),
        }

        with connection:
            connection.executemany(
                "INSERT INTO metadata VALUES (?, ?)",
                [(key, json.dumps(value, sort_keys=True)) for key, value in metadata.items()],
            )

        connection.close()
        connection = None

        temporary_path.rename(database_path)

        return stats

    except BaseException:
        if connection is not None:
            connection.close()

        temporary_path.unlink(missing_ok=True)
        raise
