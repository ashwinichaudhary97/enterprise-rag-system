"""Construct an evidence-aware subset of the enterprise corpus."""

import random
import sqlite3
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any

from enterprise_rag.ingestion.bm25_mining import mine_related_records


@dataclass
class CorpusSelection:
    """Selected record identities grouped by selection category."""

    evidence: list[str]
    related: list[str]
    background: list[str]

    @property
    def record_ids(self) -> list[str]:
        """Return all selected record identities."""
        return self.evidence + self.related + self.background


def collect_required_ids(
    questions: Iterable[dict[str, Any]],
) -> set[str]:
    """Collect unique annotated supporting document IDs."""
    return {doc_id for question in questions for doc_id in (question["expected_doc_ids"] or [])}


def collect_evidence_records(
    connection: sqlite3.Connection,
    required_ids: set[str],
) -> list[str]:
    """Collect every stored version of each required document."""
    evidence = []
    missing = []

    for doc_id in sorted(required_ids):
        rows = connection.execute(
            """
            SELECT record_id
            FROM documents
            WHERE doc_id = ?
            ORDER BY record_id
            """,
            (doc_id,),
        ).fetchall()

        if not rows:
            missing.append(doc_id)
        else:
            evidence.extend(row[0] for row in rows)

    if missing:
        raise ValueError(
            f"Missing or unusable evidence: {len(missing)} documents. Example IDs: {missing[:5]}"
        )

    return evidence


def sample_background_records(
    connection: sqlite3.Connection,
    excluded_ids: set[str],
    count: int,
    *,
    seed: int = 42,
) -> list[str]:
    """Uniformly sample eligible records with bounded memory."""
    if count < 0:
        raise ValueError("count must be non-negative")

    if count == 0:
        return []

    rng = random.Random(seed)
    reservoir = []
    eligible_count = 0

    cursor = connection.execute("SELECT record_id FROM documents ORDER BY record_id")

    try:
        for (record_id,) in cursor:
            if record_id in excluded_ids:
                continue

            eligible_count += 1

            if len(reservoir) < count:
                reservoir.append(record_id)
            else:
                index = rng.randrange(eligible_count)

                if index < count:
                    reservoir[index] = record_id
    finally:
        cursor.close()

    if len(reservoir) != count:
        raise ValueError(
            f"Requested {count} background records, but only {eligible_count} are available"
        )

    return sorted(reservoir)


def select_corpus(
    connection: sqlite3.Connection,
    required_ids: set[str],
    dev_questions: Iterable[dict[str, Any]],
    *,
    corpus_size: int,
    related_count: int,
    top_k: int = 100,
    title_weight: float = 2.0,
    content_weight: float = 1.0,
    seed: int = 42,
) -> CorpusSelection:
    """Construct a deterministic evidence-aware corpus subset."""
    if corpus_size <= 0:
        raise ValueError("corpus_size must be positive")

    if related_count < 0:
        raise ValueError("related_count must be non-negative")

    available_count = connection.execute("SELECT COUNT(*) FROM documents").fetchone()[0]

    if corpus_size > available_count:
        raise ValueError("Corpus size exceeds available records")

    evidence = collect_evidence_records(connection, required_ids)

    background_count = corpus_size - len(evidence) - related_count

    if background_count < 0:
        raise ValueError("Corpus size cannot accommodate evidence and related records")

    related = mine_related_records(
        connection,
        dev_questions,
        required_ids,
        related_count,
        top_k=top_k,
        title_weight=title_weight,
        content_weight=content_weight,
        seed=seed,
    )

    background = sample_background_records(
        connection,
        set(evidence) | set(related),
        background_count,
        seed=seed,
    )

    selection = CorpusSelection(
        evidence=sorted(evidence),
        related=sorted(related),
        background=background,
    )

    if len(selection.record_ids) != corpus_size:
        raise RuntimeError("Selected corpus size does not reconcile")

    if len(set(selection.record_ids)) != corpus_size:
        raise RuntimeError("Selected corpus contains duplicate records")

    return selection
