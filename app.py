"""Public demonstration of the enterprise RAG pipeline."""

import csv
import logging
import os
import threading
from datetime import UTC, datetime
from functools import lru_cache
from pathlib import Path
from types import SimpleNamespace

import gradio as gr
import yaml
from openai import APIConnectionError, APIStatusError

from enterprise_rag.generation.llm import create_llm_client
from enterprise_rag.indexing.qdrant_index import create_client
from enterprise_rag.ingestion.tokenizer import load_tokenizer
from enterprise_rag.pipeline import run_pipeline

ROOT = Path(__file__).resolve().parent
LOGGER = logging.getLogger(__name__)

SOURCE_TYPES = [
    "slack",
    "gmail",
    "linear",
    "google_drive",
    "confluence",
    "jira",
    "hubspot",
    "github",
    "fireflies",
]

MODES = {
    "Optimized hybrid": "optimized",
    "Dense baseline": "baseline",
}

MAX_QUESTION_LENGTH = 1000
DAILY_LIMIT = int(os.getenv("DEMO_DAILY_LIMIT", "100"))

_request_lock = threading.Lock()
_request_day = None
_request_count = 0


def read_yaml(path):
    return yaml.safe_load((ROOT / path).read_text(encoding="utf-8"))


def reserve_request():
    """Bound attempts within the current application process."""
    global _request_day, _request_count

    today = datetime.now(UTC).date()

    with _request_lock:
        if _request_day != today:
            _request_day = today
            _request_count = 0

        if _request_count >= DAILY_LIMIT:
            return False

        _request_count += 1
        return True


def gpu_task(function):
    """Enable ZeroGPU allocation only in the hosted environment."""
    if os.getenv("ENABLE_ZEROGPU", "false").lower() == "true":
        import spaces

        return spaces.GPU(duration=30)(function)

    return function


@gpu_task
def embed_queries_gpu(queries):
    """Run dense query inference within an allocated GPU session."""
    dense = get_resources().dense
    dense.model.to("cuda")

    try:
        return dense.embed_queries(queries)
    finally:
        dense.model.to("cpu")


def embed_queries_with_fallback(queries):
    """Use CPU inference when ZeroGPU quota is exhausted."""
    try:
        return embed_queries_gpu(queries)
    except Exception as exc:
        if type(exc).__name__ != "ZeroGPUQuotaExceeded":
            raise

        LOGGER.warning("ZeroGPU quota exhausted; using CPU query embedding.")
        dense = get_resources().dense
        dense.model.to("cpu")
        return dense.embed_queries(queries)


@lru_cache(maxsize=1)
def get_resources():
    """Initialize shared models and clients on the first request."""
    from enterprise_rag.indexing.embeddings import DenseEmbedder
    from enterprise_rag.indexing.sparse_embeddings import SparseEmbedder

    config = read_yaml("configs/generation.yaml")
    index_config = read_yaml("configs/optimized.yaml")

    dense = DenseEmbedder(
        **index_config["embedding"],
        device=(
            "cpu"
            if os.getenv("ENABLE_ZEROGPU", "false").lower() == "true"
            else os.getenv("EMBEDDING_DEVICE", "cpu")
        ),
    )

    sparse = SparseEmbedder(
        **index_config["sparse"],
        avg_len=166.86382614281126,
    )

    embedding = index_config["embedding"]

    tokenizer = load_tokenizer(
        embedding["model_id"],
        embedding["revision"],
    )

    qdrant = create_client(
        timeout=index_config["qdrant"]["timeout"],
    )

    llm = create_llm_client(
        base_url=config["provider"]["base_url"],
        timeout=config["provider"]["timeout"],
        max_retries=0,
    )

    return SimpleNamespace(
        config=config,
        dense=dense,
        sparse=sparse,
        tokenizer=tokenizer,
        qdrant=qdrant,
        llm=llm,
    )


def evidence_text(sources):
    sections = []

    for source in sources:
        hit = source.hit

        sections.append(
            f"[{source.source_id}] {hit.title or 'Untitled document'}\n"
            f"Source: {hit.source_type}\n"
            f"Document ID: {hit.doc_id}\n"
            f"Chunk: {hit.chunk_index}\n\n"
            f"{hit.text}"
        )

    return "\n\n" + ("\n\n" + "-" * 60 + "\n\n").join(sections)


def failed_response(message):
    """Clear result fields after an unsuccessful request."""
    return (
        "",
        message,
        "",
        "No metrics available for this request.",
        [],
        "",
    )


def answer_question(question, mode_label, source_types):
    question = (question or "").strip()

    if not question:
        return failed_response("Enter a question.")

    if len(question) > MAX_QUESTION_LENGTH:
        return failed_response("Question must contain at most 1000 characters.")

    if mode_label not in MODES:
        return failed_response("Invalid retrieval mode.")

    if any(source not in SOURCE_TYPES for source in (source_types or [])):
        return failed_response("Invalid source filter.")

    if not reserve_request():
        return failed_response("Daily demo limit reached. Please try again tomorrow.")

    try:
        resources = get_resources()

        result = run_pipeline(
            question,
            mode=MODES[mode_label],
            qdrant_client=resources.qdrant,
            llm_client=resources.llm,
            dense_embedder=(
                SimpleNamespace(embed_queries=embed_queries_with_fallback)
                if (
                    os.getenv("ENABLE_ZEROGPU", "false").lower() == "true"
                    and os.getenv("USE_GPU_EMBEDDING", "false").lower() == "true"
                )
                else resources.dense
            ),
            sparse_embedder=resources.sparse,
            tokenizer=resources.tokenizer,
            config=resources.config,
            source_types=source_types or None,
        )

    except APIStatusError as exc:
        LOGGER.warning("Provider request failed: HTTP %s", exc.status_code)

        if exc.code == "content_blocked":
            return failed_response(
                "The AI provider declined this request. Please try a different question."
            )

        if exc.status_code == 429:
            return failed_response(
                "The AI provider is rate limited. Please wait before trying again."
            )

        return failed_response(
            "The AI provider could not complete this request. Please try again later."
        )

    except APIConnectionError:
        LOGGER.warning("AI provider connection failed.")
        return failed_response(
            "The AI provider is temporarily unavailable. Please try again later."
        )

    except Exception as exc:  # noqa: BLE001
        LOGGER.error("Pipeline failed: %s", type(exc).__name__)
        return failed_response("The request could not be completed. Please try again later.")

    generation = result.generation
    answer = generation.answer

    answer_text = answer.answer

    if answer.citations:
        answer_text += "\n\nSources: " + ", ".join(answer.citations)

    status = (
        "Abstained: insufficient evidence"
        if answer.abstained
        else "Answer generated with validated citation identifiers"
    )

    metrics = (
        f"**Retrieval:** {result.retrieval.total_ms:.0f} ms\n\n"
        f"**Generation:** {generation.latency_ms / 1000:.2f} s\n\n"
        f"**End-to-end:** {result.total_latency_ms / 1000:.2f} s\n\n"
        f"**Context:** {len(result.context)} chunks / "
        f"{result.context_tokens:,} tokens\n\n"
        f"**API tokens:** {generation.input_tokens:,} input / "
        f"{generation.output_tokens:,} output\n\n"
        f"**Estimated list-price cost:** "
        f"${generation.estimated_cost_usd:.6f}"
    )

    rows = []
    seen = set()

    for hit in result.retrieval.hits:
        if hit.doc_id in seen:
            continue

        seen.add(hit.doc_id)

        rows.append(
            [
                len(rows) + 1,
                hit.source_type,
                hit.title or "Untitled document",
                hit.doc_id,
                round(hit.score, 6),
            ]
        )

        if len(rows) == 20:
            break

    cited = evidence_text(result.cited_sources) if result.cited_sources else "No sources cited."

    LOGGER.info(
        "mode=%s retrieval_ms=%.1f total_ms=%.1f input=%d output=%d cost=%.6f",
        result.mode,
        result.retrieval.total_ms,
        result.total_latency_ms,
        generation.input_tokens,
        generation.output_tokens,
        generation.estimated_cost_usd,
    )

    return (
        answer_text,
        status,
        cited,
        metrics,
        rows,
        evidence_text(result.context),
    )


def benchmark_rows():
    labels = {
        "dense": "Dense baseline",
        "sparse": "BM25 baseline",
        "hybrid": "Optimized hybrid",
    }

    with (ROOT / "results/final_evaluation.csv").open(encoding="utf-8", newline="") as handle:
        return [
            [
                labels[row["method"]],
                f"{float(row['recall_at_5']):.2%}",
                f"{float(row['mrr_at_5']):.4f}",
                f"{float(row['ndcg_at_10']):.4f}",
                f"{float(row['p95_latency_ms']):.1f}",
            ]
            for row in csv.DictReader(handle)
        ]


def generation_benchmark_rows():
    labels = {
        "correctness": "Mean correctness",
        "fact_coverage": "Reference fact coverage",
        "fully_correct": "Fully correct answers",
        "faithfulness": "Faithfulness",
        "citation_support": "Citation support",
        "appropriate_abstention": "Appropriate abstention",
    }

    path = ROOT / "results/runs/final_generation_45/matched_pair_summary.csv"

    with path.open(encoding="utf-8", newline="") as handle:
        records = {row["metric"]: row for row in csv.DictReader(handle)}

    return [
        [
            label,
            f"{float(records[metric]['baseline']):.2%}",
            f"{float(records[metric]['optimized']):.2%}",
            int(records[metric]["matched_questions"]),
        ]
        for metric, label in labels.items()
    ]


def optimization_benchmark_rows():
    labels = {
        "correctness": "Mean correctness",
        "fact_coverage": "Reference fact coverage",
        "faithfulness": "Faithfulness",
        "citation_support": "Citation support",
        "citation_valid": "Citation validity",
        "appropriate_abstention": "Appropriate abstention",
    }

    path = ROOT / "results/runs/generation_optimization/context_comparison.csv"

    with path.open(encoding="utf-8", newline="") as handle:
        records = {row["metric"]: row for row in csv.DictReader(handle)}

    return [
        [
            label,
            f"{float(records[metric]['control']):.2%}",
            f"{float(records[metric]['expanded']):.2%}",
            int(records[metric]["matched_count"]),
        ]
        for metric, label in labels.items()
    ]


def build_app():
    with gr.Blocks(title="Enterprise RAG System") as demo:
        gr.Markdown(
            "# Enterprise RAG System\n"
            "Retrieval-augmented generation across 10,000 enterprise records "
            "from nine source types. Compare dense and hybrid retrieval, "
            "inspect supporting evidence, and explore measured benchmark results.\n\n"
            "[GitHub repository](https://github.com/ashwinichaudhary97/"
            "enterprise-rag-system)"
        )

        with gr.Tab("Ask AI"):
            with gr.Row():
                with gr.Column(scale=3):
                    question = gr.Textbox(
                        label="Question",
                        placeholder="Ask about the enterprise documents...",
                        lines=3,
                        max_length=MAX_QUESTION_LENGTH,
                    )

                    mode = gr.Radio(
                        choices=list(MODES),
                        value="Optimized hybrid",
                        label="Retrieval mode",
                    )

                    sources = gr.Dropdown(
                        choices=SOURCE_TYPES,
                        multiselect=True,
                        label="Source filter (empty means all sources)",
                    )

                    submit = gr.Button("Ask AI", variant="primary")

                    with gr.Accordion("Example questions (7)", open=False):
                        gr.Examples(
                            examples=[
                                [
                                    (
                                        "What was the high-percentile latency concern "
                                        "reported after a smoke test of about 50 "
                                        "concurrent streaming chat sessions for Satellite Grove?"
                                    )
                                ],
                                [
                                    (
                                        "What failover sequence and recovery targets did "
                                        "MedThink specify for handling an EU region outage, "
                                        "including any limits on how long traffic can shift to the US?"
                                    )
                                ],
                                [
                                    (
                                        "Who owns the messy go-to-market misc assets dump "
                                        "with placeholder marketing files and micro-copy ideas "
                                        "created during a last-minute scramble before a partner call?"
                                    )
                                ],
                                [
                                    "What performance goal was set for reducing GPU out of memory incidents in the stress tests for the windowed KV cache proposal?"
                                ],
                                [
                                    "What are the retention time windows for these lightweight kernel state snapshots (in-memory cache, indexed store, and any cold archive) used for post-incident diagnostics?"
                                ],
                                [
                                    "What is the target reduction in product manager first-touch triage time for high-touch enterprise requests when using the intake checklist and minimum implementation slate?"
                                ],
                                [
                                    "For regulated customer private VPC deployments, what is the tenant-facing monthly availability target for the inference endpoint?"
                                ],
                            ],
                            inputs=[question],
                            cache_examples=False,
                        )

                with gr.Column(scale=2):
                    metrics = gr.Markdown("### Live metrics\nSubmit a question to view metrics.")

            status = gr.Textbox(label="Response status", interactive=False)

            answer = gr.Markdown(
                "### Generated answer\nYour answer will appear here.",
                sanitize_html=True,
            )

            with gr.Accordion("Cited evidence", open=True):
                cited = gr.Textbox(
                    label="Source excerpts",
                    lines=12,
                    interactive=False,
                )

            with gr.Accordion("Retrieval inspector", open=False):
                gr.Markdown(
                    "Top unique documents from the retrieved chunk rankings. "
                    "Dense similarity and hybrid RRF scores are not directly comparable."
                )

                retrieved = gr.Dataframe(
                    headers=["Rank", "Source", "Title", "Document ID", "Score"],
                    datatype=["number", "str", "str", "str", "number"],
                    interactive=False,
                )

                context = gr.Textbox(
                    label="Complete context supplied to the generator",
                    lines=15,
                    interactive=False,
                )

            submit.click(
                fn=answer_question,
                inputs=[question, mode, sources],
                outputs=[answer, status, cited, metrics, retrieved, context],
                concurrency_limit=1,
                concurrency_id="rag",
                api_name=False,
            )

        with gr.Tab("Benchmark Results"):
            gr.Markdown(
                "## Held-out retrieval evaluation\n"
                "150 held-out questions; 141 with annotated evidence.\n\n"
                "Document-level retrieval metrics on a custom evidence-aware "
                "10,000-record subset of EnterpriseRAG-Bench."
            )

            gr.Dataframe(
                headers=[
                    "Configuration",
                    "Recall@5",
                    "MRR@5",
                    "nDCG@10",
                    "P95 retrieval (ms)",
                ],
                value=benchmark_rows(),
                interactive=False,
            )

            gr.Markdown(
                "**Optimized hybrid:** +21.00 percentage points in Recall@5 "
                "over the dense baseline.\n\n"
                "These are retrieval metrics, not answer correctness metrics. "
                "Results are not official full-corpus leaderboard scores."
            )

            gr.Markdown(
                "## Held-out generation evaluation\n"
                "45 randomly sampled questions, GPT-OSS-120B generator "
                "and DeepSeek V4.1 Flash automated judge.\n\n"
                "Quality comparison on successfully evaluated question pairs."
            )

            gr.Dataframe(
                headers=[
                    "Metric",
                    "Dense baseline",
                    "Optimized hybrid",
                    "Applicable pairs",
                ],
                value=generation_benchmark_rows(),
                interactive=False,
            )

            gr.Markdown(
                "**Evaluation completion:** 35/45 baseline and 30/45 optimized. "
                "Across both modes, 19 requests were blocked by provider filtering "
                "and six judgments were truncated.\n\n"
                "Quality scores are conditional on successful evaluation "
                "and may be affected by selection bias."
            )

            gr.Markdown(
                "## Generation optimization\n"
                "Revised prompt with expanded evidence context. "
                "These results use previously evaluated questions "
                "and are not independent held-out estimates."
            )

            gr.Dataframe(
                headers=[
                    "Metric",
                    "Previous context",
                    "Expanded context",
                    "Applicable pairs",
                ],
                value=optimization_benchmark_rows(),
                interactive=False,
            )

            gr.Markdown(
                "**Selected configuration:** 15 context chunks, "
                "maximum three per document.\n\n"
                "56 of 65 attempted evaluations completed. "
                "In a separate 48-question matched reasoning comparison, "
                "the selected configuration achieved 84.38% correctness "
                "versus 82.29% with high reasoning.\n\n"
                "Overall completed expanded-context correctness was 79.46%. "
                "The final configuration has not been independently evaluated "
                "on a fresh test set."
            )

        with gr.Tab("Architecture"):
            gr.Markdown(
                "## Retrieval and generation architecture\n\n"
                "1. EnterpriseRAG-Bench corpus: 10,000 selected records.\n"
                "2. Fixed token chunking: 384 tokens, 48-token overlap.\n"
                "3. BGE-small-en-v1.5 dense embeddings and BM25 sparse vectors.\n"
                "4. Qdrant Cloud persistent vector index.\n"
                "5. Weighted reciprocal rank fusion: dense 25%, sparse 75%.\n"
                "6. Up to 15 context chunks, maximum three per document.\n"
                "7. GPT-OSS-120B grounded answer generation through Qubrid.\n"
                "8. Structured response and citation identifier validation.\n\n"
                "The dense baseline uses raw document content. The optimized "
                "mode uses normalized content, title and source metadata, and "
                "weighted dense-BM25 fusion. Both modes share the generation pipeline.\n\n"
                "The application runs on Hugging Face Spaces with Gradio, "
                "Qdrant Cloud storage, and hosted LLM inference.\n\n"
                "### Limitations\n"
                "- The corpus is a selected subset of synthetic enterprise data.\n"
                "- Retrieval may miss relevant evidence.\n"
                "- Valid citation identifiers do not guarantee factual support.\n"
                "- The hosted demo has bounded request capacity and provider safety filtering.\n"
                "- Hosted latency includes infrastructure and external service overhead.\n"
                "- Generation evaluation uses automated judgments with incomplete coverage.\n"
                "- Final generation optimization reused benchmark questions.\n\n"
                "[Source code](https://github.com/ashwinichaudhary97/"
                "enterprise-rag-system)"
            )

    return demo


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)

    build_app().queue(
        max_size=10,
        default_concurrency_limit=1,
    ).launch(
        server_name="0.0.0.0",
        show_error=False,
    )
