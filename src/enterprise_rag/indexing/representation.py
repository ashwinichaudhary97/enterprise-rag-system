"""Token-budgeted retrieval representations for document chunks."""

from tokenizers import Tokenizer

from enterprise_rag.ingestion.chunking import Chunk
from enterprise_rag.ingestion.tokenizer import count_tokens


def build_representation(
    chunk: Chunk,
    tokenizer: Tokenizer,
    *,
    include_title: bool = False,
    include_source: bool = False,
    metadata_max_tokens: int = 64,
    max_input_tokens: int = 512,
) -> str:
    """Enrich retrieval text without modifying the original chunk."""
    if metadata_max_tokens < 0:
        raise ValueError("Metadata token budget must be non-negative")

    if max_input_tokens <= 0:
        raise ValueError("Model input limit must be positive")

    content = chunk.text

    if count_tokens(tokenizer, content, add_special_tokens=True) > max_input_tokens:
        raise ValueError("Original chunk exceeds model input limit")

    if not include_title and not include_source:
        return content

    fields = []

    if include_source and chunk.source_type.strip():
        source = " ".join(chunk.source_type.split())
        fields.append(f"Source: {source}")

    if include_title and chunk.title.strip():
        title = " ".join(chunk.title.split())
        fields.append(f"Title: {title}")

    if not fields or metadata_max_tokens == 0:
        return content

    metadata = "\n".join(fields) + "\n\n"

    encoding = tokenizer.encode(metadata, add_special_tokens=False)

    limit = min(metadata_max_tokens, len(encoding.ids))

    while limit > 0:
        if limit == len(encoding.ids):
            prefix = metadata
        else:
            end = encoding.offsets[limit - 1][1]
            prefix = metadata[:end].rstrip() + "\n\n"

        combined = prefix + content

        if (
            count_tokens(tokenizer, prefix) <= metadata_max_tokens
            and count_tokens(tokenizer, combined, add_special_tokens=True) <= max_input_tokens
        ):
            return combined

        limit -= 1

    return content
