"""Budget-aware context selection from ranked document chunks."""

from collections import Counter
from collections.abc import Sequence
from typing import Literal

from enterprise_rag.ingestion.chunking import Chunk

Strategy = Literal["ranked", "unique_document", "limited_repetition"]


def select_context(
    candidates: Sequence[Chunk],
    *,
    max_chunks: int = 5,
    max_tokens: int | None = None,
    strategy: Strategy = "limited_repetition",
) -> list[Chunk]:
    """Select context while preserving the original relevance order."""
    if max_chunks <= 0:
        raise ValueError("Chunk budget must be positive")

    if max_tokens is not None and max_tokens <= 0:
        raise ValueError("Token budget must be positive")

    limits = {
        "ranked": None,
        "unique_document": 1,
        "limited_repetition": 2,
    }

    if strategy not in limits:
        raise ValueError(f"Unknown selection strategy: {strategy}")

    document_limit = limits[strategy]

    selected = []
    document_counts = Counter()
    seen_text = set()
    used_tokens = 0

    for chunk in candidates:
        if len(selected) >= max_chunks:
            break

        if not chunk.text.strip() or chunk.token_count <= 0:
            raise ValueError("Invalid candidate chunk")

        if document_limit is not None and document_counts[chunk.doc_id] >= document_limit:
            continue

        if strategy != "ranked" and chunk.text in seen_text:
            continue

        if max_tokens is not None and used_tokens + chunk.token_count > max_tokens:
            continue

        selected.append(chunk)
        document_counts[chunk.doc_id] += 1
        seen_text.add(chunk.text)
        used_tokens += chunk.token_count

    return selected
