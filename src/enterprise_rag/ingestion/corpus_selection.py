"""Collect benchmark evidence and sample enterprise documents."""

import random
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any


@dataclass
class CorpusScan:
    """Results of a complete source corpus scan."""

    evidence: list[dict[str, Any]]
    random_documents: list[dict[str, Any]]
    source_counts: dict[str, int]
    scanned_count: int
    duplicate_count: int
    invalid_count: int


def collect_required_ids(
    questions: Iterable[dict[str, Any]],
) -> set[str]:
    """Collect unique annotated supporting document IDs."""
    return {doc_id for question in questions for doc_id in (question["expected_doc_ids"] or [])}


def scan_corpus(
    documents: Iterable[dict[str, Any]],
    required_ids: set[str],
    random_count: int,
    seed: int = 42,
) -> CorpusScan:
    """Collect required evidence and uniformly sample other documents."""
    if random_count < 0:
        raise ValueError("random_count must be non-negative")

    rng = random.Random(seed)

    evidence = {}
    reservoir = []
    seen_ids = set()
    source_counts = Counter()

    scanned_count = 0
    duplicate_count = 0
    invalid_count = 0
    eligible_count = 0

    for document in documents:
        scanned_count += 1

        doc_id = document["doc_id"]
        content = document["content"]
        source = document["source_type"]

        if not doc_id or not content or not content.strip() or not source:
            invalid_count += 1
            continue

        if doc_id in seen_ids:
            duplicate_count += 1
            continue

        seen_ids.add(doc_id)
        source_counts[source] += 1

        if doc_id in required_ids:
            evidence[doc_id] = document
            continue

        eligible_count += 1

        if len(reservoir) < random_count:
            reservoir.append(document)
        elif random_count:
            index = rng.randrange(eligible_count)

            if index < random_count:
                reservoir[index] = document

    missing_ids = required_ids - evidence.keys()

    if missing_ids:
        examples = sorted(missing_ids)[:5]
        raise ValueError(
            f"Missing or unusable evidence: {len(missing_ids)} documents. Example IDs: {examples}"
        )

    if len(reservoir) < random_count:
        raise ValueError(
            f"Requested {random_count} random documents, but only {len(reservoir)} are available"
        )

    return CorpusScan(
        evidence=sorted(evidence.values(), key=lambda doc: doc["doc_id"]),
        random_documents=sorted(reservoir, key=lambda doc: doc["doc_id"]),
        source_counts=dict(sorted(source_counts.items())),
        scanned_count=scanned_count,
        duplicate_count=duplicate_count,
        invalid_count=invalid_count,
    )
