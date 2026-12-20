"""Rank-based fusion for dense and sparse retrieval."""

import math
from collections.abc import Sequence


def reciprocal_rank_fusion(
    rankings: Sequence[Sequence[str]],
    *,
    weights: Sequence[float] | None = None,
    k: int = 60,
) -> list[tuple[str, float]]:
    """Combine ranked point IDs using weighted reciprocal rank fusion."""
    if not rankings:
        raise ValueError("At least one ranking is required")

    if k <= 0:
        raise ValueError("k must be positive")

    if weights is None:
        weights = [1.0 / len(rankings)] * len(rankings)

    if len(weights) != len(rankings):
        raise ValueError("Each ranking requires one weight")

    if any(not math.isfinite(w) or w < 0 for w in weights):
        raise ValueError("Weights must be finite and non-negative")

    total_weight = sum(weights)

    if total_weight <= 0 or not math.isfinite(total_weight):
        raise ValueError("Total weight must be finite and positive")

    scores: dict[str, float] = {}
    best_ranks: dict[str, int] = {}

    for ranking, weight in zip(rankings, weights, strict=True):
        if weight == 0:
            continue

        normalized_weight = weight / total_weight
        seen: set[str] = set()

        for rank, point_id in enumerate(ranking, start=1):
            if point_id in seen:
                continue

            seen.add(point_id)

            scores[point_id] = scores.get(point_id, 0.0) + normalized_weight / (k + rank)

            best_ranks[point_id] = min(
                best_ranks.get(point_id, rank),
                rank,
            )

    return sorted(
        scores.items(),
        key=lambda item: (
            -item[1],
            best_ranks[item[0]],
            item[0],
        ),
    )
