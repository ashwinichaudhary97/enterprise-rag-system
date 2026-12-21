"""Shared retrieval and generation pipeline."""

import time
from dataclasses import dataclass
from typing import Literal

from enterprise_rag.generation.context_builder import (
    select_augmented_context,
    select_context,
)
from enterprise_rag.generation.llm import GenerationResult, generate_answer
from enterprise_rag.ingestion.chunking import Chunk, compute_chunk_id
from enterprise_rag.retrieval.hybrid import HybridSearchResult, hybrid_search
from enterprise_rag.retrieval.reranking import rerank_candidates
from enterprise_rag.retrieval.search import SearchHit, SearchResult, search

PipelineMode = Literal["baseline", "optimized"]


@dataclass(frozen=True)
class ContextSource:
    source_id: str
    hit: SearchHit
    token_count: int


@dataclass(frozen=True)
class PipelineResult:
    question: str
    mode: PipelineMode
    retrieval: SearchResult | HybridSearchResult
    context: tuple[ContextSource, ...]
    generation: GenerationResult
    context_tokens: int
    context_latency_ms: float
    total_latency_ms: float

    @property
    def cited_sources(self) -> tuple[ContextSource, ...]:
        sources = {source.source_id: source for source in self.context}
        return tuple(sources[source_id] for source_id in self.generation.answer.citations)


def hit_to_chunk(hit: SearchHit, tokenizer) -> Chunk:
    """Reconstruct a chunk without modifying the stored index."""
    return Chunk(
        chunk_id=compute_chunk_id(
            hit.record_id,
            hit.chunk_index,
            hit.text,
        ),
        record_id=hit.record_id,
        doc_id=hit.doc_id,
        source_type=hit.source_type,
        title=hit.title,
        chunk_index=hit.chunk_index,
        text=hit.text,
        token_count=len(
            tokenizer.encode(
                hit.text,
                add_special_tokens=False,
            ).ids
        ),
    )


def run_pipeline(
    question: str,
    *,
    mode: PipelineMode,
    qdrant_client,
    llm_client,
    dense_embedder,
    sparse_embedder,
    tokenizer,
    config: dict,
    max_chunks: int | None = None,
    source_types: list[str] | None = None,
    reranker=None,
) -> PipelineResult:
    """Retrieve evidence, select context and generate a validated answer."""
    if not isinstance(question, str) or not question.strip():
        raise ValueError("Question must be a non-empty string.")

    if mode not in ("baseline", "optimized"):
        raise ValueError(f"Unsupported pipeline mode: {mode}")

    question = question.strip()

    retrieval_config = config["retrieval"]
    context_config = config["context"]
    generation_config = config["generation"]

    chunk_limit = context_config["max_chunks"] if max_chunks is None else max_chunks

    if chunk_limit <= 0:
        raise ValueError("Context chunk limit must be positive.")

    token_budget = chunk_limit * context_config["chunk_size"]
    collection = config["collections"][mode]

    common = {
        "top_k": retrieval_config["candidate_depth"],
        "dense_name": retrieval_config["dense_name"],
        "sparse_name": retrieval_config["sparse_name"],
        "source_types": source_types,
    }

    started = time.perf_counter()

    if mode == "baseline":
        retrieval = search(
            qdrant_client,
            collection,
            question,
            method="dense",
            dense_embedder=dense_embedder,
            **common,
        )
    else:
        retrieval = hybrid_search(
            qdrant_client,
            collection,
            question,
            dense_embedder=dense_embedder,
            sparse_embedder=sparse_embedder,
            dense_weight=retrieval_config["dense_weight"],
            sparse_weight=retrieval_config["sparse_weight"],
            rrf_k=retrieval_config["rrf_k"],
            **common,
        )

    context_started = time.perf_counter()

    candidates = [hit_to_chunk(hit, tokenizer) for hit in retrieval.hits]

    augmentation = context_config.get("augmentation")

    if augmentation is not None:
        if mode != "optimized" or reranker is None:
            raise ValueError("Context augmentation requires optimized mode and a reranker.")

        if context_config["strategy"] != "limited_repetition":
            raise ValueError("Context augmentation requires limited_repetition.")

        scores = reranker.score(question, candidates)

        ranked_ids = rerank_candidates(
            [chunk.chunk_id for chunk in candidates],
            scores,
            depth=max(1, len(candidates)),
        )

        chunks_by_id = {chunk.chunk_id: chunk for chunk in candidates}

        selected = select_augmented_context(
            candidates,
            [chunks_by_id[chunk_id] for chunk_id in ranked_ids],
            preserve_chunks=augmentation["preserve_chunks"],
            max_chunks=chunk_limit,
            max_tokens=token_budget,
            max_chunks_per_document=context_config["max_chunks_per_document"],
        )
    else:
        selected = select_context(
            candidates,
            max_chunks=chunk_limit,
            max_tokens=token_budget,
            strategy=context_config["strategy"],
            max_chunks_per_document=context_config.get("max_chunks_per_document"),
        )

    hits_by_chunk = {
        chunk.chunk_id: hit
        for chunk, hit in zip(
            candidates,
            retrieval.hits,
            strict=True,
        )
    }

    sources = tuple(
        ContextSource(
            source_id=f"S{index}",
            hit=hits_by_chunk[chunk.chunk_id],
            token_count=chunk.token_count,
        )
        for index, chunk in enumerate(selected, start=1)
    )

    context_latency_ms = (time.perf_counter() - context_started) * 1000

    generation = generate_answer(
        llm_client,
        question,
        selected,
        model=generation_config["model"],
        **(
            {"reasoning_effort": generation_config["reasoning_effort"]}
            if "reasoning_effort" in generation_config
            else {}
        ),
        max_completion_tokens=(generation_config["max_completion_tokens"]),
        input_price_per_million=(generation_config["input_price_per_million"]),
        output_price_per_million=(generation_config["output_price_per_million"]),
    )

    return PipelineResult(
        question=question,
        mode=mode,
        retrieval=retrieval,
        context=sources,
        generation=generation,
        context_tokens=sum(chunk.token_count for chunk in selected),
        context_latency_ms=context_latency_ms,
        total_latency_ms=(time.perf_counter() - started) * 1000,
    )
