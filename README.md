# Universal AI Assistant

Local-first, site-agnostic Chrome MV3 website assistant powered by **FastAPI**, **Playwright**, **ChromaDB**, **smoothed BM25**, **`sentence-transformers`**, **SQLite** (persistent async jobs), and **Ollama** (`qwen3.5:0.8b` by default) — zero paid APIs, zero site-specific selectors.

## Architecture Overview

```mermaid
flowchart LR
    User["User (Side Panel)"] --> Ext["Chrome MV3 Extension (TypeScript)"]
    Ext -->|"GET_PAGE_MAP / EXECUTE_ACTION"| CS["Content Script (Extractor + Action Executor)"]
    Ext -->|"POST /agent/step/async + Idempotency-Key"| API["FastAPI Backend"]
    API --> Jobs["SQLite Job Manager (WAL + Recovery)"]
    Jobs --> Planner["Intent Router + Context + Bounded Planner"]
    Planner -->|"ask_site"| RAG["Hybrid Retriever (ChromaDB + Smoothed BM25)"]
    Planner -->|"guide"| Guide["Guide Mode (Strictly Non-Executing)"]
    Planner -->|"act fallback"| Ollama["Local Ollama (qwen3.5:0.8b)"]
    Planner -->|"hybrid_task"| RAG
    API -->|"POST /crawl"| Crawler["Single-Domain Playwright Crawler"]
    Crawler --> Store["backend/data/indexes/<domain>/"]
    RAG --> Store
```

## Supported Capabilities & Modes

- **Answer Mode (`ask_site`)**: Grounded Q&A from live `PageMap` data (including visible card prices, extremum queries like *cheapest* / *most expensive*, and unique `<h1>` product detail prices via `page_subject` / `page_price`) or crawled site chunks with `[1]` URL citations. Abstains with `"I could not find this on the site"` when evidence is insufficient.
- **Guide Mode (`guide`)**: Strictly non-executing step-by-step instructions referencing visible element IDs (`never` returns `planned_action`). Uses weighted name/context matching with safe light stemming (e.g., `"newest"` → `"new"` without collapsing `"news"`).
- **Act Mode (`navigate_or_act` / `hybrid_task`)**: Deterministic fast-path for unambiguous clicks, typing, dropdown selects (including single-`<select>` commands like `"Select Price (low to high)"`), searches, and safe compound step-1 actions, with authoritative `clarify` on ambiguous/missing targets and bounded local Ollama JSON fallback using a flat schema.
- **Multi-Step Context Retention**: Bounded, origin-isolated `ConversationContext` per tab handling follow-ups (`"Explain this"`, `"What is its price?"`, `"Open that page"`, `"Find more information about it"`, `"Go back to the previous result"`, `"Continue from where we stopped"`). Always revalidates against the live `PageMap` and wipes context on cross-origin transitions.
- **Async Jobs, Idempotency & Recovery**: SQLite WAL job persistence (`POST /agent/step/async`, `GET /agent/jobs/{job_id}`) with `Idempotency-Key` deduplication. In-flight jobs across a backend restart are marked `interrupted` (`needs_reconciliation=true`) and are never auto-replayed.
- **Safety & Grounding**: Redacts password/OTP/card values before leaving the DOM, blocks `type`/`select` on sensitive fields, requires explicit confirmation (`status="confirm"`) for submit/destructive actions and external cross-origin `<a>` links (`is_external=true`), rejects `javascript:` navigation, and enforces factual grounding & currency-consistency checks in both `hybrid_task` and `navigate_or_act`.

## Project Structure

| Path | Responsibility |
| --- | --- |
| `extension/` | Chrome MV3 side panel UI, strict TypeScript types/guards, DOM `PageMap` extractor (redaction, card/detail prices, `is_external` link flag, debounced `MutationObserver`), element-ID action executor, and `esbuild`-bundled `dist/content.js`. |
| `backend/app/schemas.py` | Strict Pydantic v2 JSON schemas (`extra="forbid"`) for every extension/backend message. |
| `backend/app/context.py` | Bounded origin-isolated `ConversationContext`, live-`PageMap` price queries, and follow-up reference resolution. |
| `backend/app/jobs.py` | Thread-safe SQLite WAL job manager with `Idempotency-Key` deduplication and startup `interrupted` recovery. |
| `backend/app/storage.py` | Domain normalization, safe slugging (path-traversal protection), and persistence under `backend/data/indexes/<domain>/`. |
| `backend/app/crawler.py` | Single-domain `sync_playwright` crawler respecting `robots.txt`, polite delay, `max_depth`, and `max_pages`. |
| `backend/app/indexer.py` | Overlapping chunker, local `sentence-transformers` embedder with thread-safe bounded query LRU cache (`64`), and persistent ChromaDB builder. |
| `backend/app/retriever.py` | Smoothed Lucene-style BM25 + dense ChromaDB cosine hybrid retrieval, deduplication, exact coverage boost, citations, and abstention. |
| `backend/app/ollama_client.py` | Local Ollama `/api/chat` structured-JSON client with bounded retries and `OLLAMA_THINK` support. |
| `backend/app/router.py` | Deterministic + Ollama fallback intent router (`ask_site`, `guide`, `navigate_or_act`, `hybrid_task`, `clarify`). |
| `backend/app/planner.py` | Bounded JSON planner loop, Guide Mode, deterministic fast-path, prompt-injection fencing, P0 grounding guard, sensitive blocking, and confirmation gates. |
| `backend/app/main.py` | FastAPI endpoints: `GET /health`, `POST /echo`, `POST /crawl`, `POST /ask`, `POST /agent/step`, `POST /agent/step/async`, `GET /agent/jobs/{job_id}`. |
| `backend/eval/` | Offline evaluation harness (`run_eval.py`, `fixtures.py`) and reports. |
| `tests/` | `pytest` suites (**143 tests**) covering schemas, API, crawler, hybrid retrieval, context retention, idempotency, grounding, Guide Mode, and safety. |
| `extension/tests/` | `node --test` suites (**45 tests**) covering API client, extractor/redaction, `is_external`, detail-page prices, executor/stale IDs, context guards, and async job polling. |

## Prerequisites

- Python 3.12 (workspace virtualenv at `.venv/`)
- Node.js & npm
- Google Chrome
- [Ollama](https://ollama.com/) installed locally

## Environment Variables

| Variable | Default | Description |
| --- | --- | --- |
| `OLLAMA_BASE_URL` | `http://127.0.0.1:11434` | Local Ollama HTTP endpoint (`http`/`https` only). |
| `OLLAMA_MODEL` | `qwen3.5:0.8b` | Local Ollama model name (e.g., `qwen3.5:0.8b`, `qwen3.5:4b`). |
| `OLLAMA_TIMEOUT_SECONDS` | `90.0` | HTTP timeout for local Ollama JSON calls. |
| `OLLAMA_MAX_RETRIES` | `2` | Bounded retry count for Ollama requests (`0`–`5`). |
| `OLLAMA_THINK` | `false` | Enable model thinking output (`true`/`false`). |
| `EMBEDDING_MODEL` | `all-MiniLM-L6-v2` | Local `sentence-transformers` embedding model name. |
| `AGENT_JOBS_DB_PATH` | `backend/data/jobs.sqlite` | SQLite database path for persistent async jobs. |
| `AGENT_JOB_TTL_SECONDS` | `3600.0` | Job record retention window in seconds. |
| `AGENT_IDEMPOTENCY_TTL_SECONDS` | `600.0` | `Idempotency-Key` deduplication window in seconds. |
| `AGENT_MAX_JOBS` | `500` | Maximum retained job rows in SQLite. |

## Quickstart (Windows PowerShell)

> **OneDrive tips:** Because this workspace lives under OneDrive, invoke `.venv\Scripts\...` directly (avoiding any older system `python` on `PATH`). When running `uvicorn`, **omit `--reload` or scope it with `--reload-dir backend`** so OneDrive sync metadata does not trigger reload loops. If `pip install` hits a transient `WinError 32` file lock inside `.venv\`, pause OneDrive sync briefly and re-run.

### 1. Install Backend Packages & Playwright Chromium

```powershell
.\.venv\Scripts\pip.exe install -r backend\requirements.txt
.\.venv\Scripts\playwright.exe install chromium
```

### 2. Start Local Ollama

```powershell
ollama serve
ollama pull qwen3.5:0.8b
```

### 3. Start the FastAPI Backend

```powershell
.\.venv\Scripts\python.exe -m uvicorn backend.app.main:app --host 127.0.0.1 --port 8000
```

Quick health check in another terminal:

```powershell
Invoke-RestMethod http://127.0.0.1:8000/health
```

Interactive OpenAPI docs and JSON Schemas: `http://127.0.0.1:8000/docs` and `http://127.0.0.1:8000/openapi.json`.

### 4. Build & Load the Chrome MV3 Extension

```powershell
npm --prefix extension install
npm --prefix extension run typecheck
npm --prefix extension run build
```

1. Open `chrome://extensions` and enable **Developer mode**.
2. Click **Load unpacked** and select `extension/` (or click **Reload** after rebuilding).
3. Open and reload any normal `http://` or `https://` tab, then click the **Universal AI Assistant** icon to open the side panel.
4. Select **Auto**, **Answer**, **Guide**, or **Act**, enter a goal or question, and click **Run Agent** (or use **Read page** / **Action Runner (Debug)**).

## API Endpoints

- `GET /health` → `HealthResponse` (`{"status": "ok"}`)
- `POST /echo` → `EchoResponse` (`{"reply": "Echo: <message>"}`)
- `POST /crawl` → Crawls one domain politely, saves `sitemap.json`, `chunks.json`, and `chroma/` under `backend/data/indexes/<domain>/` (gitignored).
- `POST /ask` → Hybrid dense + smoothed BM25 grounded Q&A returning `[1]`/`[2]` URL citations or `"I could not find this on the site"` when below `confidence_threshold` (`404` if domain is not yet crawled).
- `POST /agent/step` → Synchronous single bounded planning step returning `act`, `confirm`, `guide`, `answer`, `clarify`, or `stop` (plus `updated_context`).
- `POST /agent/step/async` → Schedules a persistent background job (`202 Accepted`, optional `Idempotency-Key` header) returning `{ job_id, status, reused }`.
- `GET /agent/jobs/{job_id}` → Polls async job status (`pending`, `running`, `completed`, `failed`, or `interrupted` with `needs_reconciliation`).

Example crawl + ask commands:

```powershell
Invoke-RestMethod -Uri "http://127.0.0.1:8000/crawl" -Method Post -ContentType "application/json" -Body '{"url":"https://example.com/","max_depth":1,"max_pages":10}'
Invoke-RestMethod -Uri "http://127.0.0.1:8000/ask" -Method Post -ContentType "application/json" -Body '{"domain":"example.com","question":"What is this site about?"}'
```

## Evaluation Harness

Run the offline evaluation suite (measures intent router accuracy, RAG `hit@k`/citations/abstention, prompt-injection resilience, sensitive-field blocking/redaction, confirmation gates, and schema strictness without modifying `backend/data/`):

```powershell
.\.venv\Scripts\python.exe -m backend.eval.run_eval
```

Optional flags: `--use-real-embedder`, `--no-write`, `--output-md <path>`, `--output-json <path>`, `--min-router-accuracy <0..1>`.

## Run All Tests

```powershell
# Backend (pytest — offline with fake LLM/embedder + real ChromaDB in tmp_path)
.\.venv\Scripts\pytest.exe -q

# Extension (TypeScript typecheck + tsc + esbuild bundle + node --test)
npm --prefix extension run typecheck
npm --prefix extension test
```

## Known Limitations

- **Cold embedding load**: The first RAG query in a fresh backend process loads `sentence-transformers` (`all-MiniLM-L6-v2`) lazily (~`19–21s` on CPU); subsequent and cached queries complete in ~`1s`.
- **CPU-only LLM fallback**: Open-ended prompts that miss deterministic/RAG fast-paths fall back to local `qwen3.5:0.8b`, which is noticeably slower on CPU and less capable than larger models.
- **Session context lifetime**: Side-panel `sessionContextByTab` is kept in memory per panel session (persists across navigations/reloads, resets when the panel or browser closes).
- **Docs-page sensitive heuristic**: Certain non-credential inputs on public documentation pages may conservatively be flagged sensitive (`safe` false positive).

## Safety & Trust Guarantees

- **Page content is untrusted data**: Scripts/styles/iframes are stripped before indexing, prompts fence `page_map` and chunks inside `<untrusted_page_map>` / `<untrusted_site_chunks>` (neutralizing closing tags), and the side panel renders all text strictly via `textContent` (never `innerHTML`).
- **Sensitive-field protection**: Password, OTP/2FA, and payment/card values are omitted from `PageMap`, excluded from `sitemap.json`, rejected by `PageMap` schemas if present, and hard-blocked from `type`/`select` in both executor and planner.
- **Action, grounding & crawl bounds**: Single-domain crawling with `robots.txt`, polite delay, `max_depth`, and `max_pages`; `http:`/`https:` scheme guards and same-origin defaults; explicit confirmation gates for submit/destructive actions and external cross-origin `<a>` links; strict Guide Mode non-execution; P0 factual grounding checks blocking un-cited/inconsistent claims; no auto-replay of interrupted tasks.
- **Git hygiene**: `.gitignore` excludes `.venv/`, `node_modules/`, `extension/dist/`, `backend/data/`, `.pytest_cache/`, `__pycache__/`, and `.env*` (except `.env.example`).
