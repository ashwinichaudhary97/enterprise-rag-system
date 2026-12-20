import sqlite3
from contextlib import closing

import pytest

from enterprise_rag.ingestion.bm25_mining import (
    build_fts_query,
    mine_related_records,
    retrieve_candidates,
    select_round_robin,
)
from enterprise_rag.ingestion.lexical_index import (
    build_lexical_index,
)


def test_query_construction():
    query = build_fts_query('What is the GPU limit for "API-v2"?')

    assert query == '"gpu" OR "limit" OR "api" OR "v2"'


def test_query_handles_special_characters():
    query = build_fts_query("GPU OR (capacity:limit) NEAR*")

    assert query == ('"gpu" OR "capacity" OR "limit" OR "near"')


def test_empty_query():
    assert build_fts_query("?!") == ""


def test_round_robin_selection():
    candidates = [
        ["a", "b", "c"],
        ["d", "e", "f"],
        ["g", "h", "i"],
    ]

    result = select_round_robin(candidates, 3, seed=42)

    assert set(result) == {"a", "d", "g"}


def test_round_robin_deduplication():
    candidates = [
        ["a", "b", "c"],
        ["a", "d", "e"],
    ]

    result = select_round_robin(candidates, 5, seed=42)

    assert len(result) == 5
    assert set(result) == {"a", "b", "c", "d", "e"}

    assert result == select_round_robin(candidates, 5, seed=42)


def test_insufficient_candidates():
    with pytest.raises(ValueError, match="unique candidates"):
        select_round_robin([["a"], ["a"]], 2)


def test_zero_requested_records():
    assert select_round_robin([["a"]], 0) == []


def test_mining_excludes_all_evidence_versions(tmp_path):
    path = tmp_path / "corpus.sqlite"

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
            ("related2", "Infrastructure", "GPU capacity"),
            ("unrelated", "Holiday", "Office closure"),
        ]
    ]

    build_lexical_index(
        records,
        path,
        dataset_id="test/dataset",
        revision="test-revision",
    )

    with closing(sqlite3.connect(path)) as connection:
        expected = {
            row[0]
            for row in connection.execute(
                """
                SELECT record_id
                FROM documents
                WHERE doc_id IN ('related1', 'related2')
                """
            )
        }

        candidates = retrieve_candidates(
            connection,
            "GPU capacity",
            {"evidence"},
            top_k=2,
        )

        assert set(candidates) == expected

        questions = [
            {
                "question_id": "q1",
                "question": "GPU capacity",
            },
            {
                "question_id": "q2",
                "question": "GPU planning",
            },
        ]

        selected = mine_related_records(
            connection,
            questions,
            {"evidence"},
            2,
            top_k=2,
        )

        assert set(selected) == expected

        assert selected == mine_related_records(
            connection,
            reversed(questions),
            {"evidence"},
            2,
            top_k=2,
        )
