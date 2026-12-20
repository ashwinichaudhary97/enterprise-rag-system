import pytest

from enterprise_rag.ingestion.corpus_selection import (
    collect_required_ids,
    scan_corpus,
)


def make_document(doc_id, content="Example enterprise content"):
    return {
        "doc_id": doc_id,
        "source_type": "github",
        "title": f"Document {doc_id}",
        "content": content,
    }


def test_collect_required_ids():
    questions = [
        {"expected_doc_ids": ["d1", "d2"]},
        {"expected_doc_ids": ["d2", "d3"]},
        {"expected_doc_ids": []},
        {"expected_doc_ids": None},
    ]

    assert collect_required_ids(questions) == {"d1", "d2", "d3"}


def test_preserves_evidence_and_sample_size():
    documents = [make_document(f"d{i}") for i in range(20)]
    required = {"d2", "d7", "d15"}

    result = scan_corpus(
        iter(documents),
        required_ids=required,
        random_count=5,
    )

    evidence_ids = {doc["doc_id"] for doc in result.evidence}
    random_ids = {doc["doc_id"] for doc in result.random_documents}

    assert evidence_ids == required
    assert len(random_ids) == 5
    assert evidence_ids.isdisjoint(random_ids)
    assert result.scanned_count == 20
    assert result.source_counts == {"github": 20}


def test_sampling_is_reproducible():
    documents = [make_document(f"d{i}") for i in range(100)]

    first = scan_corpus(iter(documents), {"d1"}, 10, seed=42)
    second = scan_corpus(iter(documents), {"d1"}, 10, seed=42)

    assert first.random_documents == second.random_documents


def test_missing_evidence_raises_error():
    documents = [make_document("d1"), make_document("d2")]

    with pytest.raises(ValueError, match="Missing or unusable evidence"):
        scan_corpus(iter(documents), {"d3"}, 1)


def test_duplicate_and_invalid_documents():
    documents = [
        make_document("d1"),
        make_document("d1"),
        make_document("d2", content="   "),
        make_document("d3"),
        make_document("d4"),
    ]

    result = scan_corpus(iter(documents), {"d1"}, 2)

    assert result.scanned_count == 5
    assert result.duplicate_count == 1
    assert result.invalid_count == 1
    assert result.source_counts == {"github": 3}
    assert len(result.evidence) == 1
    assert len(result.random_documents) == 2


def test_insufficient_random_documents():
    documents = [make_document("d1"), make_document("d2")]

    with pytest.raises(ValueError, match="only 1 are available"):
        scan_corpus(iter(documents), {"d1"}, 5)
