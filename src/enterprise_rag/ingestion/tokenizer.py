"""Tokenizer loading and token counting for embedding inputs."""

from huggingface_hub import hf_hub_download
from tokenizers import Tokenizer


def load_tokenizer(model_id: str, revision: str) -> Tokenizer:
    """Load a tokenizer from a pinned model revision."""
    tokenizer_path = hf_hub_download(
        repo_id=model_id,
        filename="tokenizer.json",
        revision=revision,
    )

    tokenizer = Tokenizer.from_file(tokenizer_path)
    tokenizer.no_truncation()
    tokenizer.no_padding()

    return tokenizer


def count_tokens(
    tokenizer: Tokenizer,
    text: str,
    *,
    add_special_tokens: bool = False,
) -> int:
    """Count tokens without silently truncating the input."""
    return len(
        tokenizer.encode(
            text,
            add_special_tokens=add_special_tokens,
        ).ids
    )
