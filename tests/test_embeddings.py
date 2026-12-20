"""Offline tests for dense embedding preparation and validation."""

from unittest.mock import Mock

import numpy as np
import pytest
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import WhitespaceSplit
from tokenizers.processors import TemplateProcessing

from enterprise_rag.indexing.embeddings import DenseEmbedder


@pytest.fixture
def embedder():
    tokenizer = Tokenizer(
        WordLevel(
            {"[UNK]": 0, "[CLS]": 1, "[SEP]": 2},
            unk_token="[UNK]",
        )
    )
    tokenizer.pre_tokenizer = WhitespaceSplit()
    tokenizer.post_processor = TemplateProcessing(
        single="[CLS] $A [SEP]",
        special_tokens=[("[CLS]", 1), ("[SEP]", 2)],
    )

    instance = DenseEmbedder.__new__(DenseEmbedder)
    instance.dimension = 384
    instance.max_input_tokens = 512
    instance.batch_size = 64
    instance.query_instruction = "Represent this sentence for searching relevant passages: "
    instance.tokenizer = tokenizer
    instance.model = Mock()

    def encode(texts, **kwargs):
        vectors = np.zeros((len(texts), 384), dtype=np.float32)
        vectors[:, 0] = 1.0
        return vectors

    instance.model.encode.side_effect = encode

    return instance


def test_document_embeddings(embedder):
    texts = ["first document", "second document"]
    vectors = embedder.embed_documents(texts)

    assert vectors.shape == (2, 384)
    assert vectors.dtype == np.float32
    assert np.allclose(np.linalg.norm(vectors, axis=1), 1.0)

    embedder.model.encode.assert_called_once_with(
        texts,
        batch_size=64,
        normalize_embeddings=True,
        convert_to_numpy=True,
        show_progress_bar=False,
        prompt="",
    )


def test_query_instruction(embedder):
    embedder.embed_queries(["  project status  "])

    inputs = embedder.model.encode.call_args.args[0]

    assert inputs == [embedder.query_instruction + "project status"]


def test_empty_batch(embedder):
    vectors = embedder.embed_documents([])

    assert vectors.shape == (0, 384)
    assert vectors.dtype == np.float32
    embedder.model.encode.assert_not_called()


def test_exact_input_budget(embedder):
    vectors = embedder.embed_documents(["word " * 510])

    assert vectors.shape == (1, 384)


def test_oversized_document_rejected(embedder):
    with pytest.raises(ValueError, match="limit"):
        embedder.embed_documents(["word " * 511])

    embedder.model.encode.assert_not_called()


def test_query_instruction_counts_toward_budget(embedder):
    with pytest.raises(ValueError, match="limit"):
        embedder.embed_queries(["word " * 510])

    embedder.model.encode.assert_not_called()


@pytest.mark.parametrize("text", ["", "   ", None, 123])
def test_invalid_document_rejected(embedder, text):
    with pytest.raises(ValueError):
        embedder.embed_documents([text])

    embedder.model.encode.assert_not_called()


def test_blank_query_rejected(embedder):
    with pytest.raises(ValueError):
        embedder.embed_queries(["   "])

    embedder.model.encode.assert_not_called()


def test_single_string_rejected(embedder):
    with pytest.raises(TypeError):
        embedder.embed_documents("document")

    with pytest.raises(TypeError):
        embedder.embed_queries("query")


@pytest.mark.parametrize(
    ("vectors", "message"),
    [
        (np.zeros((1, 128)), "shape"),
        (np.full((1, 384), np.nan), "non-finite"),
        (np.zeros((1, 384)), "normalized"),
    ],
)
def test_invalid_embedding_output_rejected(embedder, vectors, message):
    embedder.model.encode.side_effect = None
    embedder.model.encode.return_value = vectors

    with pytest.raises(ValueError, match=message):
        embedder.embed_documents(["document"])
