"""Create reproducible benchmark splits with disjoint evidence groups."""

from collections import Counter
from typing import Any

from sklearn.model_selection import StratifiedGroupKFold


def build_evidence_groups(
    questions: list[dict[str, Any]],
) -> list[str]:
    """Group questions connected by shared supporting documents."""
    parents = {question["question_id"]: question["question_id"] for question in questions}

    if len(parents) != len(questions):
        raise ValueError("Duplicate question IDs")

    def find(question_id: str) -> str:
        while parents[question_id] != question_id:
            parents[question_id] = parents[parents[question_id]]
            question_id = parents[question_id]

        return question_id

    owners = {}

    for question in questions:
        question_id = question["question_id"]

        for doc_id in question["expected_doc_ids"] or []:
            owner = owners.setdefault(doc_id, question_id)

            first = find(question_id)
            second = find(owner)

            if first != second:
                parents[max(first, second)] = min(first, second)

    return [find(question["question_id"]) for question in questions]


def split_questions(
    questions: list[dict[str, Any]],
    test_fraction: float = 0.3,
    seed: int = 42,
) -> dict[str, list[str]]:
    """Create approximately stratified, evidence-disjoint splits."""
    test_folds = round(test_fraction * 10)

    if not 1 <= test_folds <= 9:
        raise ValueError("Test fraction must be between 0.1 and 0.9")

    if abs(test_fraction - test_folds / 10) > 1e-8:
        raise ValueError("Test fraction must use increments of 0.1")

    ordered = sorted(
        questions,
        key=lambda question: question["question_id"],
    )

    groups = build_evidence_groups(ordered)
    labels = [question["question_type"] for question in ordered]

    if len(set(groups)) < 10:
        raise ValueError("At least 10 independent groups are required")

    if min(Counter(labels).values()) < 10:
        raise ValueError("Each question type requires at least 10 examples")

    splitter = StratifiedGroupKFold(
        n_splits=10,
        shuffle=True,
        random_state=seed,
    )

    test_indices = set()

    for fold, (_, indices) in enumerate(splitter.split(ordered, labels, groups)):
        if fold < test_folds:
            test_indices.update(indices.tolist())

    return {
        "dev": [
            question["question_id"]
            for index, question in enumerate(ordered)
            if index not in test_indices
        ],
        "test": [
            question["question_id"]
            for index, question in enumerate(ordered)
            if index in test_indices
        ],
    }
