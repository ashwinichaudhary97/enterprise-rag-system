import pytest

from enterprise_rag.retrieval.fusion import reciprocal_rank_fusion


def test_standard_rrf():
    results = reciprocal_rank_fusion([["a", "b"], ["c", "b"]])

    assert results[0][0] == "b"
    assert results[0][1] == pytest.approx(1 / 62)


def test_weighted_rrf():
    results = reciprocal_rank_fusion(
        [["a"], ["b"]],
        weights=[0.25, 0.75],
    )

    assert results[0][0] == "b"
    assert results[0][1] == pytest.approx(0.75 / 61)


def test_single_branch_equivalence():
    sparse = ["c", "b", "a"]

    results = reciprocal_rank_fusion(
        [["a", "d"], sparse],
        weights=[0, 1],
    )

    assert [point for point, _ in results] == sparse


def test_empty_and_duplicate_candidates():
    assert reciprocal_rank_fusion([[], []]) == []

    results = reciprocal_rank_fusion([["a", "a"], []])

    assert results == [("a", 0.5 / 61)]


@pytest.mark.parametrize(
    "weights",
    [[0, 0], [-1, 2], [1], [float("nan"), 1]],
)
def test_invalid_weights(weights):
    with pytest.raises(ValueError):
        reciprocal_rank_fusion(
            [["a"], ["b"]],
            weights=weights,
        )
