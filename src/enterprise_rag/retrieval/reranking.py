"""Cross-encoder scoring and deterministic candidate reranking."""

from collections.abc import Sequence
from dataclasses import replace

import numpy as np
from tokenizers import Tokenizer

from enterprise_rag.indexing.representation import build_representation
from enterprise_rag.ingestion.chunking import Chunk
from enterprise_rag.ingestion.tokenizer import load_tokenizer


def prepare_pair(
    query: str,
    chunk: Chunk,
    tokenizer: Tokenizer,
    *,
    max_input_tokens: int = 512,
    metadata_max_tokens: int = 64,
    include_title: bool = True,
    include_source: bool = True,
) -> tuple[str, str]:
    """Prepare a query-document pair within the model token budget."""
    if not isinstance(query, str) or not query.strip():
        raise ValueError("Query must contain non-empty text")

    if not chunk.text.strip():
        raise ValueError("Chunk must contain non-empty text")

    if max_input_tokens <= 0 or metadata_max_tokens < 0:
        raise ValueError("Invalid token budget")

    query = query.strip()

    query_tokens = len(tokenizer.encode(query, add_special_tokens=False).ids)

    pair_special_tokens = tokenizer.num_special_tokens_to_add(True)
    single_special_tokens = tokenizer.num_special_tokens_to_add(False)

    document_budget = max_input_tokens - query_tokens - pair_special_tokens

    if document_budget <= 0:
        raise ValueError("Query leaves no document token budget")

    content = chunk.text

    encoding = tokenizer.encode(content, add_special_tokens=False)

    if len(encoding.ids) > document_budget:
        limit = document_budget

        while limit > 0:
            end = encoding.offsets[limit - 1][1]
            candidate = content[:end].rstrip()

            if (
                candidate
                and len(tokenizer.encode(candidate, add_special_tokens=False).ids)
                <= document_budget
            ):
                content = candidate
                break

            limit -= 1
        else:
            raise ValueError("Unable to fit document into token budget")

    document = build_representation(
        replace(chunk, text=content),
        tokenizer,
        include_title=include_title,
        include_source=include_source,
        metadata_max_tokens=metadata_max_tokens,
        max_input_tokens=document_budget + single_special_tokens,
    )

    pair_tokens = len(tokenizer.encode(query, document, add_special_tokens=True).ids)

    if pair_tokens > max_input_tokens:
        raise ValueError("Prepared pair exceeds model input limit")

    return query, document


def rerank_candidates(
    candidate_ids: Sequence[str],
    scores: Sequence[float],
    *,
    depth: int,
) -> list[str]:
    """Reorder a scored prefix and preserve the remaining ranking."""
    if depth <= 0:
        raise ValueError("Reranking depth must be positive")

    if len(set(candidate_ids)) != len(candidate_ids):
        raise ValueError("Duplicate candidate identities")

    count = min(depth, len(candidate_ids))

    if len(scores) < count or len(scores) > len(candidate_ids):
        raise ValueError("Unexpected number of candidate scores")

    values = np.asarray(scores, dtype=np.float64)

    if values.ndim != 1 or not np.isfinite(values).all():
        raise ValueError("Scores must be finite scalar values")

    order = sorted(
        range(count),
        key=lambda index: (-values[index], index),
    )

    return [candidate_ids[index] for index in order] + list(candidate_ids[count:])


class CrossEncoderReranker:
    """Reusable batched cross-encoder inference."""

    def __init__(
        self,
        model_id: str,
        revision: str,
        *,
        max_input_tokens: int = 512,
        batch_size: int = 32,
        metadata_max_tokens: int = 64,
        include_title: bool = True,
        include_source: bool = True,
        device: str | None = None,
    ):
        if max_input_tokens <= 0 or batch_size <= 0:
            raise ValueError("Model input limit and batch size must be positive")

        if metadata_max_tokens < 0:
            raise ValueError("Metadata budget must be non-negative")

        from sentence_transformers import CrossEncoder
        from torch.nn import Identity

        self.max_input_tokens = max_input_tokens
        self.batch_size = batch_size
        self.metadata_max_tokens = metadata_max_tokens
        self.include_title = include_title
        self.include_source = include_source

        self.tokenizer = load_tokenizer(model_id, revision)

        self.model = CrossEncoder(
            model_id,
            revision=revision,
            max_length=max_input_tokens,
            device=device,
            trust_remote_code=False,
        )

        self.activation = Identity()

    def score(
        self,
        query: str,
        chunks: Sequence[Chunk],
    ) -> np.ndarray:
        """Return one raw relevance score per candidate chunk."""
        if not isinstance(query, str) or not query.strip():
            raise ValueError("Query must contain non-empty text")

        if not chunks:
            return np.empty(0, dtype=np.float32)

        pairs = [
            prepare_pair(
                query,
                chunk,
                self.tokenizer,
                max_input_tokens=self.max_input_tokens,
                metadata_max_tokens=self.metadata_max_tokens,
                include_title=self.include_title,
                include_source=self.include_source,
            )
            for chunk in chunks
        ]

        scores = self.model.predict(
            pairs,
            batch_size=self.batch_size,
            activation_fn=self.activation,
            convert_to_numpy=True,
            show_progress_bar=False,
        )

        scores = np.asarray(scores, dtype=np.float32)

        if scores.shape == (len(chunks), 1):
            scores = scores[:, 0]

        if scores.shape != (len(chunks),):
            raise ValueError("Unexpected cross-encoder output shape")

        if not np.isfinite(scores).all():
            raise ValueError("Non-finite cross-encoder scores")

        return scores
