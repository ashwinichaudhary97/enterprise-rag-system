"""Offline tests for BM25 sparse embedding behavior."""

from types import SimpleNamespace

import numpy as np
import pytest
from fastembed.sparse.bm25 import Bm25

from enterprise_rag.indexing.sparse_embeddings import SparseEmbedder


@pytest.fixture
def encoder(monkeypatch, tmp_path):
    monkeypatch.setattr(
        Bm25,
        "download_model",
        lambda *args, **kwargs: tmp_path,
    )

    (tmp_path / "english.txt").write_text("the\nand\nis\n", encoding="utf-8")

    return SparseEmbedder(cache_dir=str(tmp_path))


def test_processed_document_length(encoder):
    assert encoder.document_length("The authentication and timeout") == 2

    assert encoder.document_length("the and is") == 0


def test_average_length(encoder):
    average = encoder.fit_average_length(iter(["authentication timeout", "database"]))

    assert average == 1.5
    assert encoder.average_length == 1.5


def test_bm25_document_weights(encoder):
    documents = [
        "authentication timeout",
        "authentication authentication timeout",
        "authentication timeout database network storage",
    ]

    average = encoder.fit_average_length(documents)
    vectors = encoder.embed_documents(documents)

    query = encoder.embed_queries(["authentication"])[0]
    term_id = query.indices[0]

    weights = [dict(zip(vector.indices, vector.values))[term_id] for vector in vectors]

    for frequency, length, weight in zip([1, 2, 1], [2, 3, 5], weights):
        expected = frequency * 2.2 / (frequency + 1.2 * (0.25 + 0.75 * length / average))

        assert weight == pytest.approx(expected)

    assert weights[1] > weights[0] > weights[2]


def test_query_unit_weights_and_deduplication(encoder):
    first = encoder.embed_queries(["authentication"])[0]

    repeated = encoder.embed_queries(["authentication authentication"])[0]

    assert first == repeated
    assert len(first.indices) == 1
    assert first.values == [1.0]


def test_stemming_consistency(encoder):
    document = encoder.embed_documents(["running"])[0]
    query = encoder.embed_queries(["runs"])[0]

    assert document.indices == query.indices


def test_empty_sparse_vectors(encoder):
    document = encoder.embed_documents(["the and is"])[0]
    query = encoder.embed_queries(["the and is"])[0]

    assert document.indices == document.values == []
    assert query.indices == query.values == []


def test_deterministic_encoding(encoder):
    documents = ["database authentication timeout"]

    first = encoder.embed_documents(documents)
    second = encoder.embed_documents(documents)

    assert first == second
    assert first[0].indices == sorted(first[0].indices)


def test_empty_batches(encoder):
    assert encoder.embed_documents([]) == []
    assert encoder.embed_queries([]) == []


@pytest.mark.parametrize("average", [0, -1, float("nan"), float("inf")])
def test_invalid_average_length(encoder, average):
    with pytest.raises(ValueError):
        encoder.set_average_length(average)


def test_empty_corpus_rejected(encoder):
    with pytest.raises(ValueError):
        encoder.fit_average_length([])


def test_invalid_inputs(encoder):
    with pytest.raises(TypeError):
        encoder.embed_documents("document")

    with pytest.raises(ValueError):
        encoder.embed_queries(["   "])


@pytest.mark.parametrize(
    ("indices", "values"),
    [
        ([1, 2], [1.0]),
        ([1, 1], [1.0, 2.0]),
        ([-1], [1.0]),
        ([2**32], [1.0]),
        ([1], [float("nan")]),
        ([1], [0.0]),
    ],
)
def test_invalid_sparse_vectors(indices, values):
    embedding = SimpleNamespace(
        indices=np.asarray(indices),
        values=np.asarray(values),
    )

    with pytest.raises(ValueError):
        SparseEmbedder._convert_vector(embedding)
