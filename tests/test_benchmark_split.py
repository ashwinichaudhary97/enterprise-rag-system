import pytest

from enterprise_rag.ingestion.benchmark_split import (
    build_evidence_groups,
    split_questions,
)
from enterprise_rag.ingestion.corpus_selection import collect_required_ids


def make_question(question_id, evidence, question_type="basic"):
    return {
        "question_id": question_id,
        "question_type": question_type,
        "expected_doc_ids": evidence,
    }


def test_transitive_evidence_groups():
    questions = [
        make_question("q1", ["d1"]),
        make_question("q2", ["d1", "d2"]),
        make_question("q3", ["d2"]),
        make_question("q4", ["d3"]),
        make_question("q5", []),
        make_question("q6", []),
    ]

    groups = build_evidence_groups(questions)

    assert groups[0] == groups[1] == groups[2]
    assert len(set(groups)) == 4


def test_duplicate_question_ids_rejected():
    questions = [
        make_question("q1", ["d1"]),
        make_question("q1", ["d2"]),
    ]

    with pytest.raises(ValueError, match="Duplicate question IDs"):
        build_evidence_groups(questions)


def test_split_integrity_and_reproducibility():
    questions = [
        make_question(
            f"q{i:03}",
            [f"d{i // 2}"],
            "basic" if i < 50 else "semantic",
        )
        for i in range(100)
    ]

    first = split_questions(questions, seed=42)
    second = split_questions(
        list(reversed(questions)),
        seed=42,
    )

    assert first == second

    dev_ids = set(first["dev"])
    test_ids = set(first["test"])

    assert dev_ids.isdisjoint(test_ids)
    assert dev_ids | test_ids == {q["question_id"] for q in questions}

    dev = [q for q in questions if q["question_id"] in dev_ids]
    test = [q for q in questions if q["question_id"] in test_ids]

    assert collect_required_ids(dev).isdisjoint(collect_required_ids(test))

    assert 25 <= len(test) <= 35

    assert {q["question_type"] for q in dev} == {"basic", "semantic"}
    assert {q["question_type"] for q in test} == {"basic", "semantic"}
