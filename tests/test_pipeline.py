from pathlib import Path
from unittest.mock import Mock

import pytest
import yaml
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace

from enterprise_rag import pipeline
from enterprise_rag.generation.llm import Answer, GenerationResult
from enterprise_rag.retrieval.hybrid import HybridSearchResult
from enterprise_rag.retrieval.search import SearchHit, SearchResult


@pytest.fixture
def config():
    return yaml.safe_load(Path("configs/generation.yaml").read_text(encoding="utf-8"))


@pytest.fixture
def tokenizer():
    result = Tokenizer(WordLevel({"[UNK]": 0}, unk_token="[UNK]"))
    result.pre_tokenizer = Whitespace()
    return result


def make_hit(rank, doc_id, text):
    return SearchHit(
        point_id=f"point-{rank}",
        record_id=f"record-{doc_id}",
        doc_id=doc_id,
        source_type="slack",
        title="Project Atlas",
        chunk_index=rank - 1,
        text=text,
        rank=rank,
        score=1.0 / rank,
    )


@pytest.mark.parametrize("mode", ["baseline", "optimized"])
@pytest.mark.parametrize("strategy", ["unique_document", "limited_repetition"])
def test_pipeline(mode, strategy, config, tokenizer, monkeypatch):
    if strategy == "unique_document":
        config["context"]["strategy"] = strategy
        config["context"].pop("max_chunks_per_document", None)

    expected_docs = (
        ["doc-1", "doc-2"] if strategy == "unique_document" else ["doc-1", "doc-1", "doc-2"]
    )
    citation = f"S{len(expected_docs)}"

    hits = [
        make_hit(1, "doc-1", "Atlas launches in March."),
        make_hit(2, "doc-1", "Launch preparation is underway."),
        make_hit(3, "doc-2", "Priya owns the launch."),
    ]

    dense = Mock(
        return_value=SearchResult(
            method="dense",
            hits=hits,
            encoding_ms=10.0,
            search_ms=20.0,
            total_ms=30.0,
        )
    )

    hybrid = Mock(
        return_value=HybridSearchResult(
            method="hybrid",
            hits=hits,
            encoding_ms=15.0,
            search_ms=40.0,
            fusion_ms=1.0,
            total_ms=56.0,
        )
    )

    generate = Mock(
        return_value=GenerationResult(
            answer=Answer(
                answer=f"Priya owns the launch [{citation}].",
                citations=(citation,),
                abstained=False,
            ),
            model="openai/gpt-oss-120b",
            latency_ms=100.0,
            input_tokens=100,
            output_tokens=30,
            reasoning_tokens=10,
            estimated_cost_usd=0.0000067,
        )
    )

    monkeypatch.setattr(pipeline, "search", dense)
    monkeypatch.setattr(pipeline, "hybrid_search", hybrid)
    monkeypatch.setattr(pipeline, "generate_answer", generate)

    result = pipeline.run_pipeline(
        "Who owns the launch?",
        mode=mode,
        qdrant_client=Mock(),
        llm_client=Mock(),
        dense_embedder=Mock(),
        sparse_embedder=Mock(),
        tokenizer=tokenizer,
        config=config,
        max_chunks=len(expected_docs),
        source_types=["slack"],
    )

    assert result.mode == mode
    assert len(result.retrieval.hits) == 3
    assert len(result.context) == len(expected_docs)
    assert [source.hit.doc_id for source in result.context] == expected_docs
    assert result.cited_sources[0].source_id == citation
    assert result.cited_sources[0].hit.doc_id == "doc-2"
    assert result.context_tokens > 0
    assert result.total_latency_ms >= 0

    if mode == "baseline":
        dense.assert_called_once()
        hybrid.assert_not_called()
        call = dense.call_args
        assert call.kwargs["method"] == "dense"
    else:
        hybrid.assert_called_once()
        dense.assert_not_called()
        call = hybrid.call_args
        assert call.kwargs["dense_weight"] == 0.25
        assert call.kwargs["sparse_weight"] == 0.75

    assert call.args[1] == config["collections"][mode]
    assert call.kwargs["top_k"] == 50
    assert call.kwargs["source_types"] == ["slack"]

    generate.assert_called_once()
    selected = generate.call_args.args[2]

    assert [chunk.doc_id for chunk in selected] == expected_docs


def test_invalid_question(config, tokenizer):
    with pytest.raises(ValueError, match="Question"):
        pipeline.run_pipeline(
            " ",
            mode="baseline",
            qdrant_client=Mock(),
            llm_client=Mock(),
            dense_embedder=Mock(),
            sparse_embedder=Mock(),
            tokenizer=tokenizer,
            config=config,
        )
