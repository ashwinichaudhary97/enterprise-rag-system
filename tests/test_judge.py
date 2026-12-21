import json

import pytest

from enterprise_rag.evaluation.judge import (
    InvalidJudgmentError,
    validate_judgment,
)


def valid_payload():
    return {
        "correctness": 0.5,
        "fact_decisions": [True, False, True],
        "total_claims": 4,
        "supported_claims": 3,
        "total_citation_links": 3,
        "supported_citation_links": 2,
        "appropriate_abstention": True,
        "rationale": "One unsupported claim and one missing fact.",
    }


def test_judgment_metrics():
    result = validate_judgment(
        json.dumps(valid_payload()),
        total_facts=3,
    )

    assert result.correctness == 0.5
    assert result.covered_facts == 2
    assert result.fact_decisions == (True, False, True)
    assert result.fact_coverage == pytest.approx(2 / 3)
    assert result.faithfulness == pytest.approx(0.75)
    assert result.citation_support == pytest.approx(2 / 3)


def test_undefined_ratios():
    payload = valid_payload()
    payload.update(
        fact_decisions=[],
        total_claims=0,
        supported_claims=0,
        total_citation_links=0,
        supported_citation_links=0,
    )

    result = validate_judgment(json.dumps(payload), 0)

    assert result.fact_coverage is None
    assert result.faithfulness is None
    assert result.citation_support is None


@pytest.mark.parametrize(
    "changes",
    [
        {"correctness": 0.8},
        {"correctness": True},
        {"fact_decisions": [True, False]},
        {"fact_decisions": [True, True, True, True]},
        {"fact_decisions": [True, 1, False]},
        {"fact_decisions": [True, "false", False]},
        {"fact_decisions": None},
        {"fact_decisions": "true"},
        {"covered_facts": 3},
        {"total_claims": 1},
        {"supported_claims": 5},
        {"supported_claims": 1.5},
        {"total_citation_links": 1},
        {"supported_citation_links": True},
        {"appropriate_abstention": "true"},
        {"rationale": ""},
        {"unexpected": 1},
    ],
)
def test_invalid_judgments(changes):
    payload = valid_payload()
    payload.update(changes)

    with pytest.raises(InvalidJudgmentError):
        validate_judgment(json.dumps(payload), 3)


def test_invalid_json():
    with pytest.raises(InvalidJudgmentError):
        validate_judgment("invalid json", 3)
