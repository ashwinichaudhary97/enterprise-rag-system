"""Document-level retrieval evaluation metrics."""

import math
from collections.abc import Iterable, Sequence

import numpy as np


def unique_document_ranking(
    doc_ids: Iterable[str],
) -> list[str]:
    """Preserve the first occurrence of each document."""
    return list(dict.fromkeys(doc_ids))


def evaluate_ranking(
    retrieved_doc_ids: Sequence[str],
    expected_doc_ids: Sequence[str],
) -> dict[str, float] | None:
    """Evaluate a ranking against annotated document evidence."""
    relevant = set(expected_doc_ids)

    if not relevant:
        return None

    ranking = unique_document_ranking(retrieved_doc_ids)

    def recall(k: int) -> float:
        return len(relevant.intersection(ranking[:k])) / len(relevant)

    def reciprocal_rank(k: int) -> float:
        for rank, doc_id in enumerate(ranking[:k], start=1):
            if doc_id in relevant:
                return 1.0 / rank

        return 0.0

    def ndcg(k: int) -> float:
        dcg = sum(
            1.0 / math.log2(rank + 1)
            for rank, doc_id in enumerate(ranking[:k], start=1)
            if doc_id in relevant
        )

        ideal_dcg = sum(1.0 / math.log2(rank + 1) for rank in range(1, min(k, len(relevant)) + 1))

        return dcg / ideal_dcg

    top_10_relevant = relevant.intersection(ranking[:10])

    hit = float(bool(top_10_relevant))

    return {
        "recall_at_5": recall(5),
        "recall_at_10": recall(10),
        "recall_at_50": recall(50),
        "mrr_at_5": reciprocal_rank(5),
        "mrr_at_10": reciprocal_rank(10),
        "ndcg_at_10": ndcg(10),
        "precision_at_5": (len(relevant.intersection(ranking[:5])) / 5),
        "hit_rate_at_10": hit,
        "complete_evidence_rate_at_10": float(relevant.issubset(ranking[:10])),
        "retrieval_failure_rate_at_10": 1.0 - hit,
    }


def aggregate_metrics(
    rows: Sequence[dict[str, float]],
) -> dict[str, float]:
    """Macro-average metrics across eligible questions."""
    if not rows:
        raise ValueError("No eligible metric rows")

    keys = set(rows[0])

    if any(set(row) != keys for row in rows):
        raise ValueError("Inconsistent metric fields")

    return {key: math.fsum(row[key] for row in rows) / len(rows) for key in sorted(keys)}


def summarize_latency(
    latency_ms: Sequence[float],
) -> dict[str, float]:
    """Summarize measured retrieval latency in milliseconds."""
    if len(latency_ms) == 0:
        raise ValueError("No latency measurements")

    values = np.asarray(latency_ms, dtype=np.float64)

    if not np.isfinite(values).all() or (values < 0).any():
        raise ValueError("Invalid latency measurements")

    return {
        "p50_latency_ms": float(np.percentile(values, 50)),
        "p95_latency_ms": float(np.percentile(values, 95)),
        "p99_latency_ms": float(np.percentile(values, 99)),
    }
