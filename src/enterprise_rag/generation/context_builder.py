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
    max_chunks_per_document: int | None = None,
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

    if max_chunks_per_document is not None:
        if type(max_chunks_per_document) is not int or max_chunks_per_document <= 0:
            raise ValueError("Document chunk limit must be a positive integer.")

        if strategy != "limited_repetition":
            raise ValueError("Custom document limit requires limited_repetition.")

    document_limit = (
        limits[strategy] if max_chunks_per_document is None else max_chunks_per_document
    )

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


def select_augmented_context(
    candidates: Sequence[Chunk],
    reranked_candidates: Sequence[Chunk],
    *,
    preserve_chunks: int,
    max_chunks: int,
    max_tokens: int,
    max_chunks_per_document: int,
) -> list[Chunk]:
    """Preserve hybrid context and fill remaining slots with reranked evidence."""
    if type(preserve_chunks) is not int or not 0 < preserve_chunks < max_chunks:
        raise ValueError("Preserved chunk count must be between zero and context size.")

    original = select_context(
        candidates,
        max_chunks=max_chunks,
        max_tokens=max_tokens,
        strategy="limited_repetition",
        max_chunks_per_document=max_chunks_per_document,
    )

    return select_context(
        original[:preserve_chunks] + list(reranked_candidates),
        max_chunks=max_chunks,
        max_tokens=max_tokens,
        strategy="limited_repetition",
        max_chunks_per_document=max_chunks_per_document,
    )
