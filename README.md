# Conversation Eval

A production-ready system that scores multi-turn conversations across **300 behavioural facets** derived from the Big Five personality model and related psychological dimensions. A local LLM (via Ollama) runs a three-step LangChain reasoning chain per batch of facets; results are stored in SQLite, written to JSON, and exposed through a FastAPI backend and Streamlit dashboard.

---

## Table of contents

- [Architecture](#architecture)
- [Requirements](#requirements)
- [Quick start](#quick-start)
- [Environment variables](#environment-variables)
- [Repository layout](#repository-layout)
- [Database schema](#database-schema)
- [Evaluation pipeline](#evaluation-pipeline)
- [How to add or modify facets](#how-to-add-or-modify-facets)
- [API reference](#api-reference)
- [Streamlit UI](#streamlit-ui)
- [Scripts](#scripts)
- [Testing](#testing)
- [Output files](#output-files)
- [Known limitations](#known-limitations)

---

## Architecture

```
Conversations (JSON / API)
        │
        ▼
┌───────────────────────────────────────┐
│          FastAPI  (port 8000)         │
│  POST /evaluate  ·  GET /facets       │
│  GET  /results   ·  GET /runs         │
└─────────────────┬─────────────────────┘
                  │
                  ▼
┌───────────────────────────────────────┐
│        Evaluation pipeline            │
│                                       │
│  Step 1 (once per conversation)       │
│    ChatOllama → trait summary         │
│                                       │
│  Steps 2–3 (once per facet batch)    │
│    ChatOllama → evidence quotes       │
│    ChatOllama → JSON scores           │
└───────────┬───────────────────────────┘
            │
    ┌───────┴───────────┐
    ▼                   ▼
SQLite DB          JSON files
(eval.db)    (evaluation_results/
              chain_outputs/)
```

The LLM stack uses [LangChain Expression Language (LCEL)](https://python.langchain.com/docs/expression_language/):

- **Step 1** — one call per full conversation; produces a speaker trait summary shared across all batches.
- **Step 2** — per batch: model quotes evidence for each facet or writes "insufficient evidence".
- **Step 3** — per batch: model assigns a score (1–5) and confidence (0–1) for each facet.

---

## Requirements


| Component                        | Minimum                   |
| -------------------------------- | ------------------------- |
| Python                           | 3.11+                     |
| [uv](https://docs.astral.sh/uv/) | any recent                |
| [Ollama](https://ollama.com)     | 0.2+                      |
| VRAM (GPU)                       | 4 GB (GTX 1650 Ti tested) |
| RAM                              | 8 GB                      |
| OS                               | Windows 10+, Linux, macOS |


---

## Quick start

### 1 — Clone and install

```bash
git clone <repo-url>
cd ConversationEval

# Install all dependencies (creates .venv automatically)
uv sync
uv sync --group dev          # adds pytest
```

### 2 — Configure environment

```bash
cp .env.example .env
# For local (non-Docker) runs set OLLAMA_BASE_URL; MODEL_NAME defaults to llama3.2:3b-instruct-q4_K_M
```

### 3 — Start Ollama

**Full stack — Ollama + FastAPI + Streamlit (Docker):**

```bash
cp .env.example .env   # optional; compose loads .env for the API service when present
docker compose up --build
```

- API docs: [http://localhost:8000/docs](http://localhost:8000/docs)
- Streamlit UI: [http://localhost:8501](http://localhost:8501)
- Inside containers, the API reaches Ollama at `http://ollama:11434` (set in `docker-compose.yml`). Your host `.env` `OLLAMA_BASE_URL` is for local runs only unless you override.
- The `./data` directory is bind-mounted at `/app/data` for SQLite (`eval.db`), chain outputs, and evaluation JSON.
- The API image runs `db.seed` on startup (upsert). Ensure `data/processed/facets_registry.csv` exists on the host before first start (run `clean_facets.py` locally if needed).
- If `deploy.resources.reservations.devices` fails (no NVIDIA Container Toolkit), comment out the `deploy:` block under `ollama` in `docker-compose.yml` for CPU-only Ollama.

**Ollama only (lightweight — no API/UI images):**

```bash
docker compose up -d ollama
```

**Local Ollama install:**

```bash
ollama serve                          # starts the server
ollama pull llama3.2:3b-instruct-q4_K_M
```

### 4 — Prepare the database

```bash
# Apply schema migrations
uv run alembic upgrade head

# Seed or refresh the 300 facets from the processed CSV (upserts by facet_id)
uv run python -m db.seed

# After clean_facets.py, if you prefer a clean slate (deletes scores, runs, turns, conversations):
# uv run python -m db.seed --reset
```

> If `data/processed/facets_registry.csv` does not exist yet, run:
>
> ```bash
> uv run python scripts/clean_facets.py
> ```

### 5 — Load conversations

The repo ships 50 synthetic Big Five conversations in `data/conversations/synthetic/`.  
Load them all into the DB:

```bash
uv run python scripts/download_big5_conversations.py
```

### 6 — Evaluate a conversation

**Via CLI (no API server needed):**

```bash
uv run python scripts/run_eval_one.py big5_open_l_35062ceb
```

**Via API:**

```bash
# Start the API server
uv run uvicorn api.main:app --reload --host 0.0.0.0 --port 8000

# Evaluate an already-loaded conversation by ID
curl -X POST http://localhost:8000/api/v1/evaluate/big5_open_l_35062ceb

# Or POST a new conversation JSON
curl -X POST http://localhost:8000/api/v1/evaluate \
     -H "Content-Type: application/json" \
     -d @data/conversations/synthetic/big5_open_l_35062ceb.json
```

### 7 — Open the dashboard

```bash
uv run streamlit run ui/app.py
```

Visit [http://localhost:8501](http://localhost:8501).

---

## Environment variables


| Variable                 | Default                        | Description                                     |
| ------------------------ | ------------------------------ | ----------------------------------------------- |
| `MODEL_NAME`             | `llama3.2:3b-instruct-q4_K_M`  | Ollama model tag                                |
| `OLLAMA_BASE_URL`        | `http://127.0.0.1:11434`       | Ollama server base URL                          |
| `BATCH_SIZE`             | `5`                            | Facets evaluated per LLM call (steps 2–3)       |
| `EVAL_MAX_CONCURRENCY`   | `1`                            | Parallel batch invocations                      |
| `DATABASE_URL`           | `sqlite:///./data/eval.db`     | SQLAlchemy database URL                         |
| `EVAL_RESULTS_DIR`       | `data/evaluation_results`      | Per-run JSON output directory (empty = disable) |
| `EVAL_CHAIN_OUTPUTS_DIR` | `data/chain_outputs`           | Per-batch step JSON directory (empty = disable) |
| `STREAMLIT_API_BASE`     | `http://127.0.0.1:8000/api/v1` | API base used by the Streamlit UI               |


---

## Repository layout

```
.
├── api/
│   ├── main.py               # FastAPI app, CORS, /health
│   ├── schemas.py            # Pydantic models
│   ├── dependencies.py       # DB session dependency
│   ├── queries.py            # Shared result-building helpers
│   └── routers/
│       ├── evaluate.py       # POST /evaluate, POST /evaluate/{id}
│       ├── facets.py         # GET /facets, GET /facets/{id}
│       ├── results.py        # GET /results/{conversation_id}
│       └── runs.py           # GET /runs, GET /runs/{id}/results
│
├── evaluator/
│   ├── prompts.py            # ChatPromptTemplate definitions (steps 1–3)
│   ├── chain.py              # LCEL chains (_trait_summary_chain, _eval_chain)
│   ├── pipeline.py           # Orchestration, DB persistence, JSON export
│   └── parser.py             # JSON output parsing and validation
│
├── db/
│   ├── models.py             # SQLAlchemy ORM (Facet, Conversation, Turn, Score, EvaluationRun)
│   ├── session.py            # Engine, session factory, init_db
│   ├── seed.py               # Seed facets_registry.csv → DB
│   └── migrations/           # Alembic migration versions
│
├── ui/
│   └── app.py                # Streamlit dashboard (4 pages)
│
├── scripts/
│   ├── clean_facets.py                  # Raw CSV → facets_registry.csv
│   ├── download_big5_conversations.py   # Load synthetic conversations into DB
│   └── run_eval_one.py                  # CLI: evaluate one conversation
│
├── data/
│   ├── raw/                  # Original Facets_Assignment.csv
│   ├── processed/            # facets_registry.csv (300 facets)
│   ├── conversations/
│   │   └── synthetic/        # 50 Big Five JSON conversations
│   ├── evaluation_results/   # Per-run JSON output files
│   └── chain_outputs/        # Per-batch step 1/2/3 raw LLM outputs
│
├── tests/
│   ├── test_api.py
│   ├── test_parser.py
│   ├── test_chain_outputs.py
│   └── test_results_json.py
│
├── docker/
│   ├── Dockerfile.api          # FastAPI + uv
│   ├── Dockerfile.ui           # Streamlit + uv
│   ├── api-entrypoint.sh       # seed + uvicorn
│   └── ollama-entrypoint.sh    # Pulls model on first container start
├── docker-compose.yml
├── pyproject.toml
└── .env.example
```

---

## Database schema

Five tables live in `data/eval.db` (SQLite). The entity relationships are:

```
facets
  └──< scores >──┐
                 ├── turns         >── conversations
                 ├── facets
                 └── evaluation_runs >── conversations
```

| Table | Primary key | Notable columns |
|-------|-------------|-----------------|
| `facets` | `facet_id` (STRING, e.g. `facet_001`) | `facet_name`, `domain`, `subdomain`, `scorability` (`HIGH`/`MEDIUM`/`LOW`/`NOT_SCORABLE`), `evaluation_strategy` (`OBSERVE`/`INFER`/`SKIP`), `score_anchor_1/3/5`, `batch_group`, `sensitivity_flag` |
| `conversations` | `conversation_id` (STRING) | `domain`, `language`, `scenario_tags`, `total_turns`, `source`, `created_at` |
| `turns` | `id` (INTEGER, autoincrement) | `conversation_id` (FK), `turn_id`, `role`, `content`, `timestamp` · Index on `(conversation_id, turn_id)` |
| `evaluation_runs` | `id` (INTEGER, autoincrement) | `conversation_id` (FK), `model_name`, `batch_size`, `total_facets`, `status`, `duration_sec`, `completed_at` |
| `scores` | `id` (INTEGER, autoincrement) | `run_id` (FK), `turn_id` (FK → `turns.id`), `facet_id` (FK), `conversation_id` (FK), `score` (1–5), `confidence` (0–1), `evidence_summary`, `skipped`, `skip_reason` · Unique constraint on `(run_id, turn_id, facet_id)` |

**Indexes**

| Index | Columns |
|-------|---------|
| `ix_turns_conversation_turn` | `turns(conversation_id, turn_id)` |
| `ix_scores_run_facet` | `scores(run_id, facet_id)` |
| `ix_scores_conversation` | `scores(conversation_id)` |

Migrations are managed with Alembic. To create a new migration after changing `db/models.py`:

```bash
uv run alembic revision --autogenerate -m "describe your change"
uv run alembic upgrade head
```

---

## Evaluation pipeline

### Facet scoring rubric


| Score | Meaning                                                            |
| ----- | ------------------------------------------------------------------ |
| 1     | Absent — no observable signal; default for "insufficient evidence" |
| 2     | Weak or ambiguous hint (indirect implication only)                 |
| 3     | One clear, direct quote supports the facet                         |
| 4     | Multiple quotes or one very explicit demonstration                 |
| 5     | Trait repeatedly and unambiguously dominant throughout             |


### Confidence scale


| Range   | Meaning                                   |
| ------- | ----------------------------------------- |
| 0.0–0.2 | Cannot be inferred from this conversation |
| 0.1–0.3 | Insufficient evidence (score must be 1)   |
| 0.4–0.6 | Weak or indirect evidence                 |
| 0.7–0.9 | One direct supporting quote               |
| 1.0     | Multiple explicit quotes                  |


### LLM call count

For **N batches** of `BATCH_SIZE` facets over one conversation:

- 1 trait-summary call (step 1)
- N evidence calls (step 2)
- N scoring calls (step 3)

**Total: 2N + 1 calls.** With `BATCH_SIZE=10` and 300 scorable facets: **61 LLM calls**.

### Conversation format

```json
{
  "conversation_id": "my_conv_001",
  "domain": "customer_support",
  "language": "en",
  "scenario_tags": ["complaint", "refund"],
  "turns": [
    { "turn_id": 1, "role": "user",  "content": "I need help with my order." },
    { "turn_id": 2, "role": "agent", "content": "Of course, let me look that up." }
  ]
}
```

---

## How to add or modify facets

The facet registry lives in `data/processed/facets_registry.csv` (300 rows). Every column maps directly to the `facets` table — see [Database schema](#database-schema) for the full column list.

### Option A — Edit the processed CSV directly (preserves existing scores)

1. Open `data/processed/facets_registry.csv`.
2. Add new rows or edit existing ones. **Do not change `facet_id` values** for existing rows — scores in the DB reference them by ID.
3. Assign the next sequential ID to any new rows (e.g. `facet_301`).
4. Upsert into the DB (existing scores are untouched):

```bash
uv run python -m db.seed
```

### Option B — Regenerate from the raw source (resets facet IDs)

1. Edit `data/raw/Facets_Assignment.csv`.
2. Re-run the cleaning script — this regenerates `facets_registry.csv` and reassigns all `facet_id` values from `facet_001` upward:

```bash
uv run python scripts/clean_facets.py
```

3. Because IDs may have shifted, existing scores would reference wrong facets. Wipe all evaluation data and re-seed:

```bash
uv run python -m db.seed --reset
```

> **Warning:** `--reset` deletes all rows from `scores`, `evaluation_runs`, `turns`, and `conversations` before re-seeding facets.

### Editing metadata fields

Any column other than `facet_id` and `facet_name` can be safely updated via a plain upsert (`db.seed` without `--reset`). Useful changes:

| Field | Effect |
|-------|--------|
| `scorability` | Set to `NOT_SCORABLE` to exclude a facet from scoring |
| `evaluation_strategy` | `SKIP` causes the pipeline to omit the facet from LLM batches |
| `score_anchor_1/3/5` | Behavioural anchor text injected into the Step 3 scoring prompt |
| `sensitivity_flag` | `True` marks the facet for optional filtering in the UI |
| `batch_group` | Controls which LLM batch the facet is assigned to (integer, 1-indexed) |
| `domain` / `subdomain` | Used for filtering in the Facet Registry UI page |

---

## API reference

The API runs on `http://localhost:8000`. Interactive docs: [http://localhost:8000/docs](http://localhost:8000/docs).


| Method | Path                                 | Description                                       |
| ------ | ------------------------------------ | ------------------------------------------------- |
| `GET`  | `/api/v1/health`                     | Ollama reachability + model name                  |
| `POST` | `/api/v1/evaluate`                   | Submit conversation JSON, evaluate, return scores |
| `POST` | `/api/v1/evaluate/{conversation_id}` | Evaluate a conversation already in the DB         |
| `GET`  | `/api/v1/facets`                     | List all facets (`?domain=&scorability=`)         |
| `GET`  | `/api/v1/facets/{facet_id}`          | Single facet detail                               |
| `GET`  | `/api/v1/results/{conversation_id}`  | Latest scores for a conversation                  |
| `GET`  | `/api/v1/runs`                       | All evaluation runs (`?limit=100`)                |
| `GET`  | `/api/v1/runs/{run_id}/results`      | Scores for a specific run                         |


---

## Streamlit UI

Start with `uv run streamlit run ui/app.py` (API must be running).


| Page                      | Description                                                                                    |
| ------------------------- | ---------------------------------------------------------------------------------------------- |
| **Evaluate Conversation** | Upload/paste JSON or enter a stored conversation ID                                            |
| **Score Heatmap**         | Plotly heatmap: all facets × conversation, colour = score, hover shows confidence and evidence |
| **Facet Registry**        | Searchable table with domain/scorability filters and CSV export                                |
| **Run History**           | All past runs with duration and status; per-run score CSV download                             |


---

## Scripts


| Script                                      | Purpose                                                                               |
| ------------------------------------------- | ------------------------------------------------------------------------------------- |
| `scripts/clean_facets.py`                   | Transforms `data/raw/Facets_Assignment.csv` into `data/processed/facets_registry.csv` |
| `scripts/download_big5_conversations.py`    | Generates and loads 50 synthetic Big Five conversations into the DB                   |
| `scripts/run_eval_one.py <conversation_id>` | Runs the full pipeline for one conversation without starting the API                  |


---

## Output files

### `data/evaluation_results/{conversation_id}_run_{id}.json`

Full run summary with all scores:

```json
{
  "conversation_id": "big5_open_l_35062ceb",
  "run_id": 7,
  "model_name": "llama3.2:3b-instruct-q4_K_M",
  "status": "completed",
  "duration_sec": 42.1,
  "scores": [
    {
      "facet": "Empathy",
      "facet_id": "facet_012",
      "score": 4,
      "confidence": 0.85,
      "evidence_summary": "Agent immediately acknowledged the user's stress.",
      "skipped": false,
      "skip_reason": null
    }
  ]
}
```

### `data/chain_outputs/{conversation_id}/batch_{n}.json`

Raw LLM output for each batch — useful for debugging prompt quality:

```json
{
  "conversation_id": "big5_open_l_35062ceb",
  "batch_index": 1,
  "facets": ["Empathy", "Assertiveness", "..."],
  "step1_trait_summary": "Speaker A is warm and proactive...",
  "step2_evidence": "Empathy: 'I'm so glad I could help you'\n...",
  "step3_scores_raw": "[{\"facet\": \"Empathy\", \"score\": 4, ...}]"
}
```

---

## Known limitations

| Limitation | Detail |
|------------|--------|
| **English-only prompts** | The three LangChain prompt templates are written in English. Conversations in other languages (the `language` field is stored but not acted on) will produce unreliable scores. |
| **Single-speaker assumption** | The pipeline scores behavioural traits for "the speaker" as a whole, not per-role. Multi-party conversations (more than one `user`/`agent` pair) are not distinguished. |
| **SQLite concurrency** | SQLite allows only one writer at a time. Running multiple `POST /evaluate` requests simultaneously will cause lock contention. Switch `DATABASE_URL` to a PostgreSQL DSN for concurrent workloads. |
| **No API authentication** | The FastAPI service has no auth layer. Do not expose port 8000 publicly without adding a reverse proxy with authentication. |
| **Facet ID stability** | `facet_id` values are positionally assigned (`facet_001`…`facet_300`). Re-running `clean_facets.py` after adding or removing raw rows shifts all IDs and invalidates existing scores — use `db.seed --reset` in that case. |
| **Unbounded output directories** | `data/evaluation_results/` and `data/chain_outputs/` grow indefinitely. There is no built-in rotation or cleanup; prune them manually as needed. |
| **`EVAL_MAX_CONCURRENCY > 1` risk** | Increasing `EVAL_MAX_CONCURRENCY` speeds up batch processing but can exhaust Ollama's VRAM and cause OOM crashes on low-VRAM GPUs. The safe default is `1`. |
| **Confidence scale overlap** | The documented confidence ranges `0.0–0.2` and `0.1–0.3` overlap by design (they are LLM-guidance bands, not hard boundaries), but this can be confusing when interpreting raw values. |
| **No multi-model comparison** | Each evaluation run is tied to a single `MODEL_NAME`. Comparing scores across different models requires running separate evaluations and joining on `facet_id` manually. |

