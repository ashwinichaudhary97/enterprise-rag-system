"""Deterministic, token-aware document chunking."""

import hashlib
import json
from dataclasses import dataclass

from tokenizers import Tokenizer

from enterprise_rag.ingestion.boundaries import (
    choose_window_end,
    structural_boundaries,
)
from enterprise_rag.ingestion.tokenizer import count_tokens


@dataclass(frozen=True)
class Chunk:
    """A text segment linked to its original document record."""

    chunk_id: str
    record_id: str
    doc_id: str
    source_type: str
    title: str
    chunk_index: int
    text: str
    token_count: int


def compute_chunk_id(
    record_id: str,
    chunk_index: int,
    text: str,
) -> str:
    """Generate a stable identity for a document segment."""
    identity = json.dumps(
        [record_id, chunk_index, text],
        ensure_ascii=False,
        separators=(",", ":"),
    )
    return hashlib.sha256(identity.encode("utf-8")).hexdigest()


def chunk_document(
    record: dict,
    tokenizer: Tokenizer,
    *,
    chunk_size: int = 384,
    overlap: int = 48,
    max_input_tokens: int = 512,
    content_field: str = "raw_content",
    strategy: str = "fixed",
    min_boundary_fraction: float = 0.75,
) -> list[Chunk]:
    """Split a document into overlapping token-budgeted text segments."""
    if strategy not in {"fixed", "source_aware"}:
        raise ValueError("Unsupported chunking strategy")

    if not 0 < min_boundary_fraction <= 1:
        raise ValueError("Invalid minimum boundary fraction")

    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")

    if not 0 <= overlap < chunk_size:
        raise ValueError("overlap must be smaller than chunk_size")

    if content_field not in {"raw_content", "content"}:
        raise ValueError("Unsupported content field")

    special_tokens = count_tokens(tokenizer, "", add_special_tokens=True)

    if chunk_size + special_tokens > max_input_tokens:
        raise ValueError("Chunk budget exceeds model input limit")

    text = record[content_field]

    if not isinstance(text, str) or not text.strip():
        raise ValueError("Document content must be non-empty text")

    encoding = tokenizer.encode(text, add_special_tokens=False)
    offsets = encoding.offsets
    total_tokens = len(encoding.ids)

    if total_tokens == 0:
        raise ValueError("Document contains no encodable tokens")

    boundaries = (
        structural_boundaries(text, record["source_type"], offsets)
        if strategy == "source_aware"
        else ([], [])
    )

    chunks = []
    start = 0

    while start < total_tokens:
        end = min(start + chunk_size, total_tokens)

        if strategy == "source_aware":
            end = choose_window_end(
                start,
                end,
                total_tokens,
                chunk_size,
                overlap,
                boundaries,
                min_boundary_fraction,
            )

        while end > start:
            char_start = 0 if start == 0 else offsets[start][0]
            char_end = len(text) if end == total_tokens else offsets[end][0]

            chunk_text = text[char_start:char_end]

            actual_tokens = count_tokens(tokenizer, chunk_text)
            input_tokens = count_tokens(
                tokenizer,
                chunk_text,
                add_special_tokens=True,
            )

            if 0 < actual_tokens <= chunk_size and input_tokens <= max_input_tokens:
                break

            end -= 1
        else:
            raise ValueError("Unable to construct a valid token window")

        chunk_index = len(chunks)

        chunks.append(
            Chunk(
                chunk_id=compute_chunk_id(record["record_id"], chunk_index, chunk_text),
                record_id=record["record_id"],
                doc_id=record["doc_id"],
                source_type=record["source_type"],
                title=record["title"],
                chunk_index=chunk_index,
                text=chunk_text,
                token_count=actual_tokens,
            )
        )

        if end == total_tokens:
            break

        start = max(start + 1, end - overlap)

    return chunks
