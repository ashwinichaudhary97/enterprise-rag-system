"""BM25 sparse embeddings for Qdrant-managed IDF scoring."""

import math
from collections.abc import Iterable, Sequence

import numpy as np
from fastembed.sparse.bm25 import Bm25, remove_non_alphanumeric
from qdrant_client.models import SparseVector


class SparseEmbedder:
    """Reusable BM25 encoder with corpus-specific length normalization."""

    def __init__(
        self,
        model_id: str = "Qdrant/bm25",
        *,
        avg_len: float = 256.0,
        k: float = 1.2,
        b: float = 0.75,
        language: str = "english",
        token_max_length: int = 40,
        batch_size: int = 256,
        cache_dir: str | None = None,
    ):
        if not math.isfinite(k) or k <= 0:
            raise ValueError("k must be finite and positive")

        if not 0 <= b <= 1:
            raise ValueError("b must be between zero and one")

        if token_max_length <= 0 or batch_size <= 0:
            raise ValueError("Token length and batch size must be positive")

        self.batch_size = batch_size

        self.model = Bm25(
            model_name=model_id,
            avg_len=avg_len,
            k=k,
            b=b,
            language=language,
            token_max_length=token_max_length,
            cache_dir=cache_dir,
        )

        self.set_average_length(avg_len)

    @property
    def average_length(self) -> float:
        return self.model.avg_len

    def set_average_length(self, avg_len: float) -> None:
        """Set the measured average length of the indexed representation."""
        if not math.isfinite(avg_len) or avg_len <= 0:
            raise ValueError("Average length must be finite and positive")

        self.model.avg_len = avg_len

    def document_length(self, text: str) -> int:
        """Count terms using the same preprocessing as BM25 weighting."""
        cleaned = remove_non_alphanumeric(text)
        tokens = self.model.tokenizer.tokenize(cleaned)

        # FastEmbed 0.10.0 uses post-stemming length for BM25.
        return len(self.model._stem(tokens))

    def fit_average_length(self, texts: Iterable[str]) -> float:
        """Measure corpus average length without retaining documents."""
        total_terms = 0
        document_count = 0

        for text in texts:
            total_terms += self.document_length(text)
            document_count += 1

        if document_count == 0:
            raise ValueError("Cannot measure an empty corpus")

        average = total_terms / document_count
        self.set_average_length(average)

        return average

    @staticmethod
    def _validate_texts(texts: Sequence[str]) -> None:
        if isinstance(texts, str):
            raise TypeError("Expected a sequence of strings")

        if any(not isinstance(text, str) or not text.strip() for text in texts):
            raise ValueError("Sparse inputs must contain non-empty text")

    @staticmethod
    def _convert_vector(embedding) -> SparseVector:
        """Convert and validate a sparse vector for Qdrant."""
        indices = np.asarray(embedding.indices)
        values = np.asarray(embedding.values)

        if indices.ndim != 1 or values.ndim != 1:
            raise ValueError("Sparse vectors must be one-dimensional")

        if len(indices) != len(values):
            raise ValueError("Sparse indices and values must align")

        if not np.issubdtype(indices.dtype, np.integer):
            raise ValueError("Sparse indices must be integers")

        if np.any(indices < 0) or np.any(indices > 2**32 - 1):
            raise ValueError("Sparse indices exceed the supported range")

        if len(np.unique(indices)) != len(indices):
            raise ValueError("Sparse indices must be unique")

        if not np.isfinite(values).all() or np.any(values <= 0):
            raise ValueError("Sparse weights must be finite and positive")

        order = np.argsort(indices)

        return SparseVector(
            indices=indices[order].tolist(),
            values=values[order].astype(float).tolist(),
        )

    def embed_documents(self, texts: Sequence[str]) -> list[SparseVector]:
        """Encode documents without applying IDF."""
        self._validate_texts(texts)

        if not texts:
            return []

        vectors = [
            self._convert_vector(embedding)
            for embedding in self.model.embed(
                texts,
                batch_size=self.batch_size,
            )
        ]

        if len(vectors) != len(texts):
            raise ValueError("Unexpected sparse embedding count")

        return vectors

    def embed_queries(self, queries: Sequence[str]) -> list[SparseVector]:
        """Encode query terms with unit weights."""
        self._validate_texts(queries)

        if not queries:
            return []

        vectors = [self._convert_vector(embedding) for embedding in self.model.query_embed(queries)]

        if len(vectors) != len(queries):
            raise ValueError("Unexpected sparse query embedding count")

        return vectors
