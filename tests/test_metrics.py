"""Verify retrieval metrics against known rankings."""

import math

import pytest

from enterprise_rag.evaluation.metrics import (
    aggregate_metrics,
    evaluate_ranking,
    summarize_latency,
    unique_document_ranking,
)


def test_document_ranking_deduplication():
    assert unique_document_ranking(["a", "a", "b", "c", "b"]) == ["a", "b", "c"]


def test_perfect_ranking():
    metrics = evaluate_ranking(["a", "b"], ["a", "b"])

    assert metrics["recall_at_5"] == 1.0
    assert metrics["mrr_at_5"] == 1.0
    assert metrics["ndcg_at_10"] == 1.0
    assert metrics["precision_at_5"] == 0.4
    assert metrics["complete_evidence_rate_at_10"] == 1.0
    assert metrics["retrieval_failure_rate_at_10"] == 0.0


def test_partial_evidence_and_duplicate_chunks():
    metrics = evaluate_ranking(["x", "a", "a", "y"], ["a", "b"])

    assert metrics["recall_at_5"] == 0.5
    assert metrics["mrr_at_5"] == 0.5
    assert metrics["precision_at_5"] == 0.2

    expected_ndcg = (1 / math.log2(3)) / (1 + 1 / math.log2(3))

    assert metrics["ndcg_at_10"] == pytest.approx(expected_ndcg)

    assert metrics["hit_rate_at_10"] == 1.0
    assert metrics["complete_evidence_rate_at_10"] == 0.0


def test_cutoff_behavior():
    ranking = [f"irrelevant-{i}" for i in range(5)]
    ranking.append("a")

    metrics = evaluate_ranking(ranking, ["a"])

    assert metrics["recall_at_5"] == 0.0
    assert metrics["mrr_at_5"] == 0.0
    assert metrics["recall_at_10"] == 1.0
    assert metrics["mrr_at_10"] == pytest.approx(1 / 6)


def test_empty_retrieval():
    metrics = evaluate_ranking([], ["a"])

    assert metrics["retrieval_failure_rate_at_10"] == 1.0

    assert all(
        value == 0.0 for key, value in metrics.items() if key != "retrieval_failure_rate_at_10"
    )


def test_no_annotated_evidence():
    assert evaluate_ranking(["a"], []) is None


def test_macro_average():
    rows = [
        evaluate_ranking(["a"], ["a"]),
        evaluate_ranking(["x"], ["b"]),
    ]

    summary = aggregate_metrics(rows)

    assert summary["recall_at_5"] == 0.5
    assert summary["hit_rate_at_10"] == 0.5
    assert summary["retrieval_failure_rate_at_10"] == 0.5


def test_latency_percentiles():
    summary = summarize_latency([10, 20, 30, 40, 50])

    assert summary["p50_latency_ms"] == 30.0
    assert summary["p95_latency_ms"] == pytest.approx(48.0)
    assert summary["p99_latency_ms"] == pytest.approx(49.6)
