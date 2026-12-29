# AIOps Assistant

An AI-powered incident investigation and operational support assistant built with Python, FastAPI, LangChain, LangGraph, Ollama and PostgreSQL/pgvector.

The project demonstrates how an enterprise backend can combine large language models (LLMs), structured responses, retrieval-augmented generation (RAG), controlled tool calling and stateful workflow orchestration to support troubleshooting in a microservices environment.

The example domain is banking technology: payment services, FX dependencies, transaction failures, service timeouts and incident escalation. All operational examples are for development and learning, not live banking operations.

## Objectives

- Assist engineers in understanding incidents and identifying investigation steps.
- Retrieve relevant operational runbooks instead of relying exclusively on model knowledge.
- Generate structured, source-cited incident guidance.
- Execute only registered, scoped, read-only simulated diagnostic tools.
- Orchestrate multi-step investigations with explicit state, conditional routing, parallel execution and bounded retries.
- Evaluate answer quality, retrieval behavior, citation integrity and safety.

## Features

| Capability | Implementation |
| --- | --- |
| Basic incident chat | LangChain prompts and asynchronous model invocation |
| Structured output | Pydantic schemas and validated incident analysis |
| Tool calling | Registered diagnostic tools, typed arguments, execution results and scope checks |
| Local LLM inference | Ollama with Qwen 2.5 7B in the development setup |
| Document ingestion | Runbook loading, chunking, embeddings and persistent vector storage |
| Semantic retrieval | PostgreSQL/pgvector cosine-distance search, top-k and similarity thresholds |
| Metadata filtering | Exact-match filters for document ID, document type, source and data source |
| Grounded RAG | Bounded context, structured generation, server-resolved citations and insufficient-context handling |
| Evaluation | Repeatable RAG scenarios, metrics and JSON reports |
| Agentic workflows | LangGraph state, conditional routing, RAG/tool nodes, parallel investigations and bounded retry loops |

> **Safety boundary:** This is an advisory-only development project. Diagnostic tool results are simulated; the assistant does not verify live service health, access live account data, restart services, book FX or execute payments. A timeout is not proof of a failed transaction, and the assistant must not authorize a payment or FX retry merely because a timeout occurred.

## Architecture

```mermaid
flowchart TD
    U[Engineer / API client] --> API[FastAPI controllers]
    API --> S[Application services]
    S --> C[LangChain incident chains]
    C --> M[Ollama chat model]
    C --> T[Validated tool executor]
    T --> D[Simulated diagnostic tools]
    API --> R[RAG chain]
    R --> E[Ollama embedding model]
    R --> V[Runbook retriever]
    E --> V
    V --> P[(PostgreSQL + pgvector)]
    V --> B[Bounded context and source registry]
    B --> R
    R --> M
    R --> A[Structured answer and citation validation]
    A --> U
    G[LangGraph investigation workflows] --> R
    G --> T
    G --> M
    I[Runbook ingestion script] --> E
    I --> P
    Q[Evaluation runner] --> API
```

### Main layers

| Layer | Responsibility |
| --- | --- |
| Controllers | HTTP endpoints, request validation and error mapping |
| Services | Application-level incident and chat operations |
| Chains | Prompt composition, model calls, generation and output validation |
| Clients | Shared LLM and embedding model adapters |
| RAG | Runbook retrieval, filtering, context assembly and source grounding |
| Tools | Diagnostic tool definitions, argument validation and execution control |
| Graphs | State transitions, conditional routing and investigation orchestration |
| Schemas | Typed request, response, metadata and structured-output contracts |
| Evaluation | Repeatable checks of API behavior and RAG quality |

The FastAPI lifespan initializes shared dependencies, including model clients, chains, services and the vector store. SQLAlchemy manages asynchronous PostgreSQL connections, and shutdown releases vector-store resources.

### RAG request flow

1. Validate the question, retrieval settings and optional metadata filter.
2. Generate an embedding for the question using the configured Ollama embedding model.
3. Search the pgvector table for relevant runbook chunks, applying metadata restrictions.
4. Convert retrieval distances to similarity scores as appropriate; reject results below the configured threshold.
5. Deduplicate results and assemble a bounded context with stable source identifiers.
6. Return an insufficient-context response when there is no usable evidence.
7. Generate a structured answer from the supplied context. For supported safety-critical cases such as FX retry guidance, use deterministic policy handling.
8. Validate that citation identifiers refer to the actual retrieved context. Generate cited text and response source metadata in application code.
9. Return the answer, sources, retrieval statistics, model details and latency.

Valid citations establish source provenance; they do not independently prove that every generated claim is correct. The evaluation suite provides additional regression checks.

### Agentic incident investigation

The LangGraph lesson workflows extend the core application without letting the LLM execute unrestricted actions:

```mermaid
flowchart TD
    A[Incident input] --> B[Classify and plan investigation]
    B --> C{Investigation required?}
    C -->|Runbook| R[Retrieve relevant guidance]
    C -->|Diagnostics| T[Execute scoped simulated tools]
    C -->|Both| P[Parallel investigation]
    P --> R
    P --> T
    R --> J[Collect evidence]
    T --> J
    J --> K{Retryable technical failure and budget available?}
    K -->|Yes| L[Bounded retry of failed investigation step]
    L --> J
    K -->|No| S[Summarize findings and limitations]
```

The workflows progress from deterministic state routing to LLM classification, RAG integration, tool integration, parallel branches and controlled retry loops. The retry budget applies to diagnostic/retrieval operations, **not** financial transactions. Graph examples are runnable modules; no graph-specific REST endpoint is assumed.

## Technology stack

| Technology / package | Purpose |
| --- | --- |
| Python | Backend and workflow implementation |
| `fastapi`, `uvicorn` | REST APIs and ASGI server |
| `pydantic`, `pydantic-settings` | Typed validation and environment-based settings |
| `langchain`, `langchain-core` | Prompts, messages, runnables, schemas and tool abstractions |
| `langchain-ollama` | ChatOllama and Ollama embedding integration |
| `langchain-postgres` | PGEngine and PGVectorStore adapters |
| `langgraph` | Stateful investigation graphs and conditional transitions |
| `sqlalchemy` | Async database engine, connection pooling and SQL queries |
| PostgreSQL + pgvector | Persistent runbook metadata, embeddings and similarity search |
| `httpx` | HTTP requests and API evaluation |
| `unittest`, `unittest.mock` | Unit, regression and mocked dependency tests |
| Ollama | Local model inference |

Install the versions in the repository's requirements file rather than independently upgrading individual packages. Use the asynchronous PostgreSQL driver specified by the project's configuration and requirements.

## Project structure

Logical layout based on the lesson implementations (some supporting filenames and locations may differ in the checked-out project):

```text
ai-ops-assistant/
├── app/
│   ├── main.py
│   ├── config/         # Application and vector-store settings
│   ├── clients/        # LLM and embedding adapters
│   ├── controllers/    # Chat, incident, tool and RAG APIs
│   ├── services/       # Application operations
│   ├── schemas/        # Pydantic models
│   ├── chains/         # Incident, structured, tool and RAG chains
│   ├── tools/          # Diagnostic tools and tool executor
│   ├── rag/            # Chunking, storage, retrieval and context building
│   └── graphs/         # LangGraph incident workflows
├── scripts/            # Runbook ingestion and development utilities
├── evaluation/         # RAG cases, metrics, evaluator and runner
├── tests/              # Unit and regression tests
├── requirements.txt
├── .env                # Local configuration; do not commit
├── .gitignore
└── README.md
```

Runbook documents, database setup scripts and generated evaluation reports are maintained separately from application code. Check their exact directories in the repository.

## Getting started

### 1. Prerequisites

- Python version compatible with the repository dependencies
- Ollama installed locally
- PostgreSQL with the pgvector extension (accessible from the application)
- Runbook input documents
- Git and a terminal

### 2. Install Python dependencies

From the project root:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pip check
```

On macOS, use `python3` instead of `python` to create the virtual environment if necessary.

### 3. Start Ollama and download models

The development application uses a custom Ollama port, `11436`. If the server is not already running, start it in a separate terminal:

```bash
OLLAMA_HOST=127.0.0.1:11436 ollama serve
```

Then download the models into that running Ollama service:

```bash
OLLAMA_HOST=127.0.0.1:11436 ollama pull qwen2.5:7b
OLLAMA_HOST=127.0.0.1:11436 ollama pull nomic-embed-text

curl -sS http://127.0.0.1:11436/api/tags
```

The runbook index in this setup expects 768-dimensional embeddings. Changing the embedding model requires checking its output dimensions and rebuilding/re-embedding the index where necessary; embeddings from different models are not interchangeable.

### 4. Configure the application

Use the repository settings classes and its environment template, if present. Example local configuration:

```dotenv
APP_NAME=AIOps Assistant
APP_VERSION=1.0.0
APP_ENV=development
APP_PORT=8001

LLM_PROVIDER=ollama
LLM_MODEL=qwen2.5:7b
LLM_BASE_URL=http://127.0.0.1:11436/
LLM_TEMPERATURE=0.0
LLM_TIMEOUT=120
LLM_NUM_PREDICT=1024

PGVECTOR_HOST=127.0.0.1
PGVECTOR_PORT=5432
PGVECTOR_DATABASE=banking_ai
PGVECTOR_USER=banking_user
PGVECTOR_PASSWORD=replace_with_local_password
PGVECTOR_SCHEMA=public
PGVECTOR_TABLE=runbook_chunks
PGVECTOR_POOL_SIZE=5
PGVECTOR_MAX_OVERFLOW=5
```

Set the database name and credentials to match your own PostgreSQL instance. Check the embedding-related settings in the project configuration and use `nomic-embed-text` with the same Ollama base URL and expected dimensions.

Keep `.env`, credentials, virtual environments, generated reports containing sensitive content and local backups out of Git. Confirm that the environment file is ignored:

```bash
git check-ignore -v .env
git ls-files -- .env
```

The first command should identify an ignore rule; the second should print nothing for an untracked environment file.

### 5. Prepare PostgreSQL and pgvector

Connect to the development database as an appropriately privileged user:

```sql
SELECT current_database(), current_user;
CREATE EXTENSION IF NOT EXISTS vector;
SELECT extversion FROM pg_extension WHERE extname = 'vector';
```

Use the repository's vector-store initialization script or database setup procedure to create the runbook table before starting ingestion. The LangChain vector-store adapter expects the following columns in `public.runbook_chunks` for the lesson configuration:

| Column | Purpose |
| --- | --- |
| `langchain_id` | Stable chunk identifier |
| `content` | Runbook chunk text |
| `embedding` | Vector embedding (768 dimensions for this setup) |
| `langchain_metadata` | JSONB metadata, including document and chunk identity |

You can inspect the actual schema with `psql`:

```sql
\d+ public.runbook_chunks
```

The Lesson 9.6.7 index migration, `001_runbook_search_indexes.sql`, is intended for an **existing** compatible table. Locate it in the checkout and apply it after table initialization. It creates:

- An HNSW cosine-distance index for vector retrieval.
- A GIN index on JSONB metadata for containment filters.
- An expression index for document ID lookups.

If the table or schema is customized, review and adapt the migration before applying it. Index creation can acquire locks; perform it against the development database or through an approved migration process.

### 6. Ingest runbooks

```bash
python -m scripts.ingest_runbooks
```

The ingestion pipeline loads runbook documents, prepares chunks with source metadata, embeds them and persists them in pgvector. Consult the ingestion script for its input directory and duplicate-document behavior before repeating ingestion.

Verify storage:

```sql
SELECT COUNT(*) FROM public.runbook_chunks;
```

### 7. Start FastAPI

```bash
python -m uvicorn app.main:app --reload --port 8001
```

- API base URL: http://127.0.0.1:8001
- Swagger UI: http://127.0.0.1:8001/docs
- OpenAPI: http://127.0.0.1:8001/openapi.json

`--reload` is for development only.

## API endpoints

The application exposed the following routes during development. Swagger UI is the authoritative contract for the local checkout.

| Method | Endpoint | Purpose |
| --- | --- | --- |
| GET | `/health` | Application health |
| POST | `/api/v1/chat` | Basic incident guidance |
| POST | `/api/v1/incidents/analyze` | Structured incident analysis |
| POST | `/api/v1/incidents/investigate` | Tool-assisted investigation |
| POST | `/api/v1/rag/ask` | Source-grounded runbook answers |

### Health check

```bash
curl -sS http://127.0.0.1:8001/health | python -m json.tool
```

### Basic incident guidance

```bash
curl -sS -X POST http://127.0.0.1:8001/api/v1/chat \
  -H 'Content-Type: application/json' \
  -d '{
    "message": "Investigate FX service timeout",
    "service_name": "payment-service",
    "environment": "production",
    "log_excerpt": "ERROR: FX service request timed out"
  }' | python -m json.tool
```

The environment label above is sample input only; it does not connect the assistant to a production environment.

### Structured incident analysis

```bash
curl -sS -X POST http://127.0.0.1:8001/api/v1/incidents/analyze \
  -H 'Content-Type: application/json' \
  -d '{
    "message": "Analyze an FX dependency timeout",
    "service_name": "payment-service",
    "environment": "staging",
    "log_excerpt": "FX request timed out"
  }' | python -m json.tool
```

### Tool-assisted investigation

```bash
curl -sS -X POST http://127.0.0.1:8001/api/v1/incidents/investigate \
  -H 'Content-Type: application/json' \
  -d '{
    "message": "Check payment service health and recent errors",
    "service_name": "payment-service",
    "environment": "staging"
  }' | python -m json.tool
```

Registered diagnostic tools include `get_service_health` and `get_recent_errors`. The executor validates tool names, arguments and environment/service scope before invocation. The payment service may investigate its explicitly allowed FX dependency in the same environment. Results are simulated and labeled accordingly.

### RAG question with metadata filtering

```bash
curl -sS -X POST http://127.0.0.1:8001/api/v1/rag/ask \
  -H 'Content-Type: application/json' \
  -d '{
    "question": "What checks are required before considering a retry after an FX booking timeout?",
    "top_k": 5,
    "min_similarity": 0.5,
    "metadata_filter": {
      "document_id": "fx-timeout-runbook"
    }
  }' | python -m json.tool
```

The response contract includes the answer and status, source identifiers, document and chunk metadata, excerpts, similarity, retrieval statistics, model information, latency, token usage when available and indicators of LLM use, live-data verification and executed actions. For an FX timeout, approved deterministic guidance must not authorize retry solely because a timeout occurred. Exact results depend on the installed runbooks.

### Negative test: unsupported metadata field

```bash
curl -i -X POST http://127.0.0.1:8001/api/v1/rag/ask \
  -H 'Content-Type: application/json' \
  -d '{
    "question": "FX timeout",
    "metadata_filter": {"unknown_field": "invalid"}
  }'
```

Expected: HTTP 422 for an unsupported filter field.

## LangGraph workflow examples

Run from the repository root after installing the corresponding graph modules. RAG/tool-enabled examples also require the local database, ingested runbooks and model server.

| Lesson | Focus | Execution |
| --- | --- | --- |
| 9.7.1 | State, nodes and conditional routing | `python -m app.graphs.incident_triage_graph` |
| 9.7.2 | LLM-assisted incident triage | `python -m app.graphs.llm_incident_triage_graph` |
| 9.7.3 | RAG-based investigation | `python -m app.graphs.rag_incident_triage_graph` |
| 9.7.3 tool extension | Scoped diagnostic tool calls | `python -m app.graphs.tool_incident_triage_graph` |
| 9.7.4 | Parallel investigations and evidence aggregation | `python -m app.graphs.parallel_incident_triage_graph --verify` |
| 9.7.5 | Bounded retries and failure routing | `python -m app.graphs.bounded_incident_triage_graph --verify` |

The latest lesson design has an explicit total retry budget and retries only eligible investigation failures. Parallel branches aggregate findings into graph state. A completed graph can still report unavailable evidence or unresolved findings.

## Testing and evaluation

### Run the unit tests

```bash
python -m unittest discover -s tests -v
```

Focused RAG tests:

```bash
python -m unittest discover -s tests -p 'test_rag_chain.py' -v
python -m unittest discover -s tests -p 'test_rag_evaluation.py' -v
```

The RAG regression scenarios cover:

- Empty retrieval results and similarity thresholds
- Context size limits and duplicate chunks
- Invalid metadata and fabricated/mismatched citations
- Structured output errors and insufficient context
- FX timeout retry guardrails, including incorrect source identity
- Downstream database failures

### End-to-end RAG evaluation

With the API running and runbooks ingested:

```bash
python -m evaluation.runner \
  --suite all \
  --base-url http://127.0.0.1:8001 \
  --output evaluation_reports/lesson968_report.json
```

The evaluation runner checks grounding, citation correctness and coverage, expected content, metadata filtering, unsafe retry guidance, prompt-injection cases and operational metrics such as request latency and token usage. It generates a JSON report and returns a nonzero exit code when checks fail.

Earlier development checks included a successful 21-test RAG regression run. Run the complete suite again after installing or changing graph modules. Evaluation metrics are regression indicators for the provided test cases, not a guarantee of model accuracy or production readiness.

## Security and reliability considerations

- Validate inputs and structured outputs at application boundaries.
- Restrict tool execution to a fixed registry and approved diagnostic scope.
- Treat retrieved runbooks and log excerpts as data, not executable instructions.
- Use bounded retrieval context and explicit insufficient-context handling.
- Validate citations against retrieved source identities instead of accepting arbitrary model-generated references.
- Never expose credentials, account details or sensitive production logs in prompts or repositories.
- Use database/user access controls and parameterized queries.
- Keep model calls, diagnostic retries and graph transitions bounded.
- Explicitly distinguish simulated data from verified operational evidence.
- Require human/operator authorization for real remediation or financial transactions. This application does not implement such execution.

## Troubleshooting

| Symptom | Check |
| --- | --- |
| Ollama connection refused | Check the configured port and `curl http://127.0.0.1:11436/api/tags`. |
| Ollama port already in use | Check whether the intended Ollama instance is already running before starting another. |
| PostgreSQL connection failure | Verify host, port, database name, user and credentials. |
| Vector dimension mismatch | Check the embedding model and stored vector dimension; re-embed when required. |
| RAG returns insufficient context | Verify ingestion, metadata filters, similarity threshold and document relevance. |
| Invalid or unsupported provider response | Check model compatibility, structured-output parsing and server logs. Do not bypass citation validation. |
| HTTP 422 | Inspect the request validation details and Swagger schema. |
| ASGI app not found | From the project root, verify `app/main.py` defines `app` and imports successfully. |

For local diagnostics on macOS:

```bash
lsof -nP -iTCP:8001 -sTCP:LISTEN
python -c "from app.main import app; print(app.title)"
```

Stop a development server with Ctrl+C in its terminal.

## Roadmap

Further production-oriented extensions:

- Persisted LangGraph checkpoints and conversation/thread identifiers.
- Human-in-the-loop approval and resumable investigations.
- Dedicated graph APIs and workflow observability.
- Authentication, authorization and tenant isolation.
- Secure integrations with approved monitoring systems and incident management platforms.
- Dependency timeouts, resilience policies, audit trails and additional evaluation coverage.
- Containerization and deployment pipelines.

## Scope

A hands-on GenAI backend engineering project demonstrating LangChain, RAG, pgvector, structured output, safe tool calling and LangGraph orchestration in an incident-management use case. It is intended for learning, architecture experimentation and portfolio demonstration, not autonomous production incident resolution.
