# Architecture and Deployment

## Deployment Overview

The application is deployed publicly on Hugging Face Spaces.

- Application: Gradio
- Hosting: Hugging Face ZeroGPU with CPU-first inference
- Vector storage: Qdrant Cloud
- Generation: GPT-OSS-120B through Qubrid
- Source control and CI: GitHub and GitHub Actions

[Live application](https://huggingface.co/spaces/ashwini786/enterprise-rag-system)

## System Components

| Component | Responsibility |
| --- | --- |
| ingestion | Corpus preparation, normalization and token-aware chunking |
| indexing | Dense and sparse representations and Qdrant indexing |
| retrieval | Dense search, BM25 search and weighted rank fusion |
| generation | Context selection, prompting and response validation |
| evaluation | Retrieval metrics and evaluation utilities |
| pipeline.py | End-to-end retrieval and generation orchestration |
| app.py | Interactive application and request handling |

The application imports the same core package used by the evaluation
scripts. Retrieval and generation logic are not duplicated in the UI.

## Request Flow

1. Validate the question, retrieval mode and optional source filters.
2. Check the application request allowance.
3. Encode the query and retrieve candidate chunks from Qdrant.
4. Apply weighted rank fusion in optimized hybrid mode.
5. Select up to 15 context chunks, with at most three per document
   and a 5,760-token content budget.
6. Submit the question and selected evidence to the generation model.
7. Validate the structured response and citation identifiers.
8. Display the answer, source excerpts, retrieval results and metrics.

The dense baseline uses the raw-content index. The optimized mode
uses normalized content, title and source metadata, and weighted
dense-BM25 retrieval.

Both modes share the generation pipeline and context-selection policy.

## Generation and Evidence

The generation model receives the question and selected source
excerpts with request-local citation identifiers.

The prompt instructs the model to answer using the supplied evidence,
treat document content as untrusted data, and abstain when evidence
is insufficient.

Structured response validation checks answer fields, abstention
consistency and citation identifiers.

Citation identifiers are mapped back to retrieved document excerpts.
Identifier validation does not independently establish factual
correctness or citation entailment.

## Local Execution

The local development environment uses Python 3.11 and uv.

Install the application and embedding dependencies:

    uv sync --locked --extra app --extra embeddings

Configure the following environment variables:

| Variable | Purpose |
| --- | --- |
| QDRANT_URL | Qdrant Cloud endpoint |
| QDRANT_API_KEY | Access to configured collections |
| QUBRID_API_KEY | Hosted generation access |

The configured Qdrant collections must already exist. To use a
different Qdrant instance, construct the required indexes and update
the collection configuration in configs/generation.yaml.

Launch:

    uv run --locked python app.py

## Hugging Face Deployment

The hosted application uses the Gradio SDK with Python 3.12.12
and ZeroGPU hardware.

Deployment files include:

- app.py
- src/enterprise_rag/
- configs/generation.yaml
- configs/optimized.yaml
- results/final_evaluation.csv
- results/runs/final_generation_45/matched_pair_summary.csv
- results/runs/generation_optimization/context_comparison.csv
- requirements.txt
- LICENSE
- Space README.md containing hosting configuration

The Space requirements.txt is populated from the repository's
requirements-zerogpu.txt.

The repository maintains separate dependency specifications for
local development, CPU deployment and ZeroGPU compatibility.

The hosted runtime imports the package directly from src rather
than installing the local Python 3.11 package distribution.

### Space secrets

- QDRANT_URL
- QDRANT_API_KEY
- QUBRID_API_KEY

### Space variables

| Variable | Value |
| --- | --- |
| PYTHONPATH | src |
| ENABLE_ZEROGPU | true |
| EMBEDDING_DEVICE | cpu |
| USE_GPU_EMBEDDING | false |
| DEMO_DAILY_LIMIT | 50 |
| GRADIO_ANALYTICS_ENABLED | False |

### Query embedding execution

Dense query embedding runs on the hosted CPU by default, without requesting GPU allocation.

Optional GPU execution is available through USE_GPU_EMBEDDING=true.
If ZeroGPU quota is exhausted, the application automatically falls back to CPU inference using the same embedding model.

Both automatic CPU fallback and consecutive CPU-first requests were verified in the public deployment.

Sparse encoding, retrieval orchestration, response validation
and UI processing do not require a dedicated GPU.

Qdrant search and LLM inference are provided by external services.
Corpus indexing is performed separately from application startup.

## Operational Controls

- Server-side credentials are not exposed through the application.
- Deployment database credentials have read-only access to the
  required collections.
- Hosted inference uses a restricted API key.
- Question length and source-filter values are validated.
- The application uses a bounded request queue.
- Public inference requests are processed with concurrency limited
  to one.
- A process-local daily request counter limits demo usage.
- Failed requests clear previous answers, evidence and metrics.
- Provider rejection, rate limiting and connection failures return
  user-facing status messages.

The daily request counter resets on process restart. Provider-side
limits provide an additional layer of usage control.

## Observability

The application displays:

- Retrieval latency
- Generation latency
- End-to-end latency
- Selected context size and content token count
- API input and output token usage
- Estimated list-price inference cost

Estimated cost is calculated from configured model prices and
reported token usage. It is not a measurement of actual billing.

Application logs include request performance metrics and failure
categories without logging question text.

## Verification

The deployed application has been verified for:

- Public access without Hugging Face authentication.
- Dense baseline and optimized hybrid inference.
- Answer generation and citation display.
- Retrieval inspection and live metrics.
- Clearing previous answer and metrics after invalid input.

Local verification includes simulated provider rejection,
input validation, request-limit handling, lint checks and the
automated project test suite.

## Limitations

Hosted latency includes infrastructure and external service
overhead. It is not directly comparable to
warm-model retrieval benchmark latency.

The application depends on external service availability,
provider safety filtering and configured usage limits.

Retrieval quality has been evaluated on a held-out benchmark
partition. Generation quality has been measured using automated
judgments, with incomplete evaluation coverage. The final generation
configuration was selected through optimization on reused questions.

See [generation evaluation](generation_evaluation.md).
