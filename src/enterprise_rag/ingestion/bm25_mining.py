"""Mine lexically related corpus records using SQLite FTS5."""

import random
import re
import sqlite3
from collections.abc import Iterable, Sequence

from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

TOKEN_PATTERN = re.compile(r"[^\W_]+", re.UNICODE)


def build_fts_query(question: str) -> str:
    """Construct a safe lexical query from question text."""
    tokens = TOKEN_PATTERN.findall(question.lower())

    terms = list(dict.fromkeys(token for token in tokens if token not in ENGLISH_STOP_WORDS))

    # Retain original terms if stopword filtering removes everything.
    if not terms:
        terms = list(dict.fromkeys(tokens))

    return " OR ".join(f'"{term}"' for term in terms)


def retrieve_candidates(
    connection: sqlite3.Connection,
    question: str,
    required_ids: set[str],
    *,
    top_k: int = 100,
    title_weight: float = 2.0,
    content_weight: float = 1.0,
) -> list[str]:
    """Retrieve ranked non-evidence record IDs for one question."""
    if top_k <= 0:
        raise ValueError("top_k must be positive")

    if title_weight <= 0 or content_weight <= 0:
        raise ValueError("BM25 weights must be positive")

    query = build_fts_query(question)

    if not query:
        return []

    cursor = connection.execute(
        """
        SELECT d.record_id, d.doc_id
        FROM documents_fts
        JOIN documents AS d
            ON d.rowid = documents_fts.rowid
        WHERE documents_fts MATCH ?
        ORDER BY
            bm25(documents_fts, ?, ?),
            d.record_id
        """,
        (query, title_weight, content_weight),
    )

    candidates = []

    try:
        for record_id, doc_id in cursor:
            if doc_id in required_ids:
                continue

            candidates.append(record_id)

            if len(candidates) == top_k:
                break
    finally:
        cursor.close()

    return candidates


def select_round_robin(
    candidate_lists: Sequence[Sequence[str]],
    count: int,
    *,
    seed: int = 42,
) -> list[str]:
    """Select unique candidates across ranked question lists."""
    if count < 0:
        raise ValueError("count must be non-negative")

    if count == 0:
        return []

    order = list(range(len(candidate_lists)))
    random.Random(seed).shuffle(order)

    iterators = [iter(candidate_lists[index]) for index in order]

    selected = []
    seen = set()

    while iterators:
        active = []

        for candidates in iterators:
            for record_id in candidates:
                if record_id in seen:
                    continue

                seen.add(record_id)
                selected.append(record_id)
                active.append(candidates)
                break

            if len(selected) == count:
                return selected

        iterators = active

    raise ValueError(
        f"Requested {count} related records, "
        f"but only {len(selected)} unique candidates are available"
    )


def mine_related_records(
    connection: sqlite3.Connection,
    questions: Iterable[dict],
    required_ids: set[str],
    count: int,
    *,
    top_k: int = 100,
    title_weight: float = 2.0,
    content_weight: float = 1.0,
    seed: int = 42,
) -> list[str]:
    """Mine and select related records from development questions."""
    if count < 0:
        raise ValueError("count must be non-negative")

    if count == 0:
        return []

    ordered_questions = sorted(
        questions,
        key=lambda question: question["question_id"],
    )

    candidate_lists = [
        retrieve_candidates(
            connection,
            question["question"],
            required_ids,
            top_k=top_k,
            title_weight=title_weight,
            content_weight=content_weight,
        )
        for question in ordered_questions
    ]

    return select_round_robin(
        candidate_lists,
        count,
        seed=seed,
    )
