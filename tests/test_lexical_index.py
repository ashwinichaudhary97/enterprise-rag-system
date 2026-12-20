import json
import sqlite3
from contextlib import closing

import pytest

from enterprise_rag.ingestion.lexical_index import (
    build_lexical_index,
)


def document(
    doc_id,
    content="Enterprise infrastructure",
    source="jira",
    title="Issue",
):
    return {
        "doc_id": doc_id,
        "source_type": source,
        "title": title,
        "content": content,
    }


def build(documents, path, batch_size=2):
    return build_lexical_index(
        documents,
        path,
        dataset_id="test/dataset",
        revision="test-revision",
        batch_size=batch_size,
    )


def test_build_index_and_search(tmp_path):
    path = tmp_path / "corpus.sqlite"

    records = [
        document("a", "Infrastructure capacity", title="GPU"),
        document("b", "GPU capacity", title="Infrastructure"),
    ]

    stats = build(records, path)

    assert stats.indexed_count == 2

    with closing(sqlite3.connect(path)) as connection:
        results = connection.execute(
            """
            SELECT d.doc_id
            FROM documents_fts
            JOIN documents AS d
                ON d.rowid = documents_fts.rowid
            WHERE documents_fts MATCH ?
            ORDER BY bm25(documents_fts, 2.0, 1.0)
        """,
            ("GPU",),
        ).fetchall()

        revision = connection.execute(
            "SELECT value FROM metadata WHERE key = 'revision'"
        ).fetchone()[0]

    assert results == [("a",), ("b",)]
    assert json.loads(revision) == "test-revision"


def test_preserve_conflicts_and_remove_exact_duplicates(tmp_path):
    path = tmp_path / "corpus.sqlite"

    first = document("shared", "Original content")
    second = document("shared", "Different content")

    stats = build(
        [first, first.copy(), second, document("other")],
        path,
    )

    assert stats.scanned_count == 4
    assert stats.indexed_count == 3
    assert stats.duplicate_count == 1
    assert stats.unique_document_ids == 2
    assert stats.conflicting_ids == 1

    with closing(sqlite3.connect(path)) as connection:
        rows = connection.execute("""
            SELECT record_id, raw_content
            FROM documents
            WHERE doc_id = 'shared'
        """).fetchall()

    assert len(rows) == 2
    assert rows[0][0] != rows[1][0]


def test_invalid_records_and_statistics(tmp_path):
    records = [
        document("valid"),
        document("blank", "   "),
        document("", "Content"),
        document("missing-source", source=""),
    ]

    stats = build(records, tmp_path / "corpus.sqlite")

    assert stats.scanned_count == 4
    assert stats.invalid_count == 3
    assert stats.indexed_count == 1
    assert stats.source_counts == {"jira": 1}
    assert stats.normalization_counts == {"unchanged": 1}


def test_normalization_preserves_raw_content(tmp_path):
    path = tmp_path / "corpus.sqlite"

    message = "From: sender@example.com\nSubject: Update\n\nGPU capacity increased"

    raw = json.dumps([message])

    stats = build(
        [document("email", raw, source="gmail")],
        path,
    )

    assert stats.normalization_counts == {"json_email_list": 1}

    with closing(sqlite3.connect(path)) as connection:
        row = connection.execute("""
            SELECT raw_content, content, normalization_method
            FROM documents
        """).fetchone()

    assert row == (raw, message, "json_email_list")


def test_existing_database_is_not_overwritten(tmp_path):
    path = tmp_path / "corpus.sqlite"

    build([document("a")], path)

    with pytest.raises(FileExistsError):
        build([document("b")], path)


def test_interrupted_build_is_not_published(tmp_path):
    path = tmp_path / "corpus.sqlite"

    def interrupted_documents():
        yield document("a")
        raise RuntimeError("Interrupted input")

    with pytest.raises(RuntimeError, match="Interrupted input"):
        build(interrupted_documents(), path, batch_size=1)

    assert not path.exists()
    assert not path.with_name("corpus.sqlite.building").exists()


def test_empty_index_is_rejected(tmp_path):
    path = tmp_path / "corpus.sqlite"

    with pytest.raises(ValueError, match="empty lexical index"):
        build([], path)

    assert not path.exists()
