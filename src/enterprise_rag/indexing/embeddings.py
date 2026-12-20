"""Batched dense embeddings with explicit input and output validation."""

from collections.abc import Sequence

import numpy as np

from enterprise_rag.ingestion.tokenizer import count_tokens, load_tokenizer


class DenseEmbedder:
    """Reusable encoder for document and query embeddings."""

    def __init__(
        self,
        model_id: str,
        revision: str,
        *,
        dimension: int = 384,
        max_input_tokens: int = 512,
        batch_size: int = 64,
        query_instruction: str = ("Represent this sentence for searching relevant passages: "),
        device: str | None = None,
    ):
        if dimension <= 0 or max_input_tokens <= 0 or batch_size <= 0:
            raise ValueError("Embedding configuration values must be positive")

        from sentence_transformers import SentenceTransformer

        self.dimension = dimension
        self.max_input_tokens = max_input_tokens
        self.batch_size = batch_size
        self.query_instruction = query_instruction

        self.tokenizer = load_tokenizer(model_id, revision)

        self.model = SentenceTransformer(
            model_id,
            revision=revision,
            device=device,
            trust_remote_code=False,
        )

        if self.model.get_sentence_embedding_dimension() != dimension:
            raise ValueError("Unexpected model embedding dimension")

        if self.model.max_seq_length < max_input_tokens:
            raise ValueError("Configured input limit exceeds model capacity")

    def _encode(self, texts: Sequence[str]) -> np.ndarray:
        """Encode validated inputs into normalized float32 vectors."""
        if isinstance(texts, str):
            raise TypeError("Expected a sequence of strings")

        if not texts:
            return np.empty((0, self.dimension), dtype=np.float32)

        for index, text in enumerate(texts):
            if not isinstance(text, str) or not text.strip():
                raise ValueError(f"Invalid embedding input at position {index}")

            token_count = count_tokens(
                self.tokenizer,
                text,
                add_special_tokens=True,
            )

            if token_count > self.max_input_tokens:
                raise ValueError(
                    f"Input {index} has {token_count} tokens; limit is {self.max_input_tokens}"
                )

        vectors = self.model.encode(
            list(texts),
            batch_size=self.batch_size,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
            prompt="",
        )

        vectors = np.asarray(vectors, dtype=np.float32)

        if vectors.shape != (len(texts), self.dimension):
            raise ValueError("Unexpected embedding output shape")

        if not np.isfinite(vectors).all():
            raise ValueError("Embedding output contains non-finite values")

        norms = np.linalg.norm(vectors, axis=1)

        if not np.allclose(norms, 1.0, atol=1e-4):
            raise ValueError("Embedding output is not L2 normalized")

        return vectors

    def embed_documents(self, texts: Sequence[str]) -> np.ndarray:
        """Embed document text without a query instruction."""
        return self._encode(texts)

    def embed_queries(self, queries: Sequence[str]) -> np.ndarray:
        """Embed queries using the configured retrieval instruction."""
        if isinstance(queries, str):
            raise TypeError("Expected a sequence of query strings")

        if any(not isinstance(query, str) or not query.strip() for query in queries):
            raise ValueError("Queries must contain non-empty text")

        texts = [self.query_instruction + query.strip() for query in queries]

        return self._encode(texts)
