import sqlite3
from contextlib import closing

import pytest

from enterprise_rag.ingestion.corpus_selection import (
    collect_evidence_records,
    collect_required_ids,
    sample_background_records,
    select_corpus,
)
from enterprise_rag.ingestion.lexical_index import (
    build_lexical_index,
)


@pytest.fixture
def connection(tmp_path):
    records = [
        {
            "doc_id": doc_id,
            "source_type": "jira",
            "title": title,
            "content": content,
        }
        for doc_id, title, content in [
            ("evidence", "GPU", "GPU capacity limit"),
            ("evidence", "GPU", "GPU capacity update"),
            ("related1", "GPU", "Capacity planning"),
            ("related2", "GPU", "GPU deployment"),
            ("background1", "Holiday", "Office closure"),
            ("background2", "Finance", "Invoice processing"),
            ("background3", "Hiring", "Interview scheduling"),
            ("background4", "Travel", "Flight booking"),
        ]
    ]

    path = tmp_path / "corpus.sqlite"

    build_lexical_index(
        records,
        path,
        dataset_id="test/dataset",
        revision="test-revision",
    )

    with closing(sqlite3.connect(path)) as db:
        yield db


def test_collect_required_ids():
    questions = [
        {"expected_doc_ids": ["a", "b"]},
        {"expected_doc_ids": ["b", "c"]},
        {"expected_doc_ids": []},
        {"expected_doc_ids": None},
    ]

    assert collect_required_ids(questions) == {"a", "b", "c"}


def test_evidence_preserves_conflicting_versions(connection):
    evidence = collect_evidence_records(connection, {"evidence"})

    assert len(evidence) == 2
    assert len(set(evidence)) == 2


def test_missing_evidence_is_rejected(connection):
    with pytest.raises(ValueError, match="Missing or unusable evidence"):
        collect_evidence_records(connection, {"evidence", "missing"})


def test_background_sampling(connection):
    excluded = set(collect_evidence_records(connection, {"evidence"}))

    first = sample_background_records(connection, excluded, 3, seed=42)

    second = sample_background_records(connection, excluded, 3, seed=42)

    assert first == second
    assert len(set(first)) == 3
    assert not excluded.intersection(first)


def test_insufficient_background(connection):
    with pytest.raises(ValueError, match="background records"):
        sample_background_records(connection, set(), 100)


def test_complete_corpus_selection(connection):
    questions = [
        {
            "question_id": "q1",
            "question": "GPU capacity deployment",
        }
    ]

    selection = select_corpus(
        connection,
        {"evidence"},
        questions,
        corpus_size=6,
        related_count=2,
        seed=42,
    )

    assert len(selection.evidence) == 2
    assert len(selection.related) == 2
    assert len(selection.background) == 2
    assert len(set(selection.record_ids)) == 6

    expected_related = {
        row[0]
        for row in connection.execute(
            """
            SELECT record_id FROM documents
            WHERE doc_id IN ('related1', 'related2')
            """
        )
    }

    assert set(selection.related) == expected_related

    assert selection == select_corpus(
        connection,
        {"evidence"},
        questions,
        corpus_size=6,
        related_count=2,
        seed=42,
    )


def test_corpus_size_cannot_discard_evidence(connection):
    with pytest.raises(ValueError, match="accommodate evidence"):
        select_corpus(
            connection,
            {"evidence"},
            [],
            corpus_size=1,
            related_count=0,
        )


def test_full_corpus_selection(connection):
    selection = select_corpus(
        connection,
        {"evidence"},
        [],
        corpus_size=8,
        related_count=0,
    )

    assert len(selection.evidence) == 2
    assert len(selection.background) == 6
    assert len(set(selection.record_ids)) == 8
