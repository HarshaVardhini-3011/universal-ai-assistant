# Universal AI Assistant

Local-first, site-agnostic Chrome MV3 assistant powered by **FastAPI**, **Playwright**, **ChromaDB**, **BM25 (`rank-bm25`)**, **`sentence-transformers`**, and **Ollama (`Qwen3.5`)** — zero paid APIs, zero site-specific selectors.

## Architecture Overview

```mermaid
flowchart LR
    User["User (Side Panel)"] --> Ext["Chrome MV3 Extension (TypeScript)"]
    Ext -->|"GET_PAGE_MAP / EXECUTE_ACTION"| CS["Content Script (Extractor + Action Executor)"]
    Ext -->|"POST /agent/step"| API["FastAPI Backend"]
    API --> Router["Intent Router"]
    Router -->|"ask_site"| RAG["Hybrid Retriever (ChromaDB + BM25)"]
    Router -->|"navigate_or_act / hybrid_task"| Planner["Bounded JSON Planner + Safety Guards"]
    Planner --> Ollama["Local Ollama (Qwen3.5)"]
    Planner -->|"hybrid_task"| RAG
    API -->|"POST /crawl"| Crawler["Single-Domain Playwright Crawler"]
    Crawler --> Store["backend/data/indexes/<domain>/"]
    RAG --> Store
```

## Project Structure

| Path | Responsibility |
| --- | --- |
| `extension/` | Chrome MV3 side panel UI, strict TypeScript types/guards, DOM `PageMap` extractor with redaction & debounced `MutationObserver`, element-ID action executor, and `esbuild`-bundled classic `dist/content.js`. |
| `backend/app/schemas.py` | Strict Pydantic v2 JSON schemas (`extra="forbid"`) for every extension/backend message. |
| `backend/app/storage.py` | Domain normalization, safe slugging (path-traversal protection), and persistence under `backend/data/indexes/<domain>/`. |
| `backend/app/crawler.py` | Single-domain `sync_playwright` crawler respecting `robots.txt`, polite delay, `max_depth`, and `max_pages`. |
| `backend/app/indexer.py` | Overlapping chunker, local `sentence-transformers` embedder, and persistent ChromaDB collection builder. |
| `backend/app/retriever.py` | Stopword-filtered `BM25Okapi` + dense cosine hybrid search, saturated BM25 scoring, citations, and abstention (`"I could not find this on the site"`). |
| `backend/app/ollama_client.py` | Local Ollama `/api/chat` structured-JSON client. |
| `backend/app/router.py` | Deterministic + Ollama fallback intent router (`ask_site`, `navigate_or_act`, `hybrid_task`, `clarify`). |
| `backend/app/planner.py` | Bounded JSON planner loop with prompt-injection fencing, unknown-ID rejection, sensitive-field blocking, and confirmation gates. |
| `backend/app/main.py` | FastAPI endpoints: `GET /health`, `POST /echo`, `POST /crawl`, `POST /ask`, `POST /agent/step`. |
| `backend/eval/` | Offline Phase 5 evaluation harness (`run_eval.py`, `fixtures.py`) and generated Markdown/JSON reports. |
| `tests/` | `pytest` suites covering schemas, endpoints, crawler, hybrid retrieval, agent safety, and evaluation harness. |
| `extension/tests/` | `node --test` suites covering API client, extractor/redaction, action executor/stale-IDs, and agent step guards. |

## Prerequisites

- Python 3.12 (workspace virtualenv at `.venv/`)
- Node.js & npm
- Google Chrome
- [Ollama](https://ollama.com/) installed locally

## Environment Variables

| Variable | Default | Description |
| --- | --- | --- |
| `OLLAMA_BASE_URL` | `http://127.0.0.1:11434` | Local Ollama HTTP endpoint (`http`/`https` only). |
| `OLLAMA_MODEL` | `qwen3.5` | Local Ollama model name (e.g., `qwen3.5`, `qwen3.5:4b`). |
| `OLLAMA_TIMEOUT_SECONDS` | `60` | HTTP timeout for local Ollama JSON calls. |
| `EMBEDDING_MODEL` | `all-MiniLM-L6-v2` | Local `sentence-transformers` embedding model name. |

## Quickstart (Windows PowerShell)

> **OneDrive tips:** Because this workspace lives under OneDrive, use `.venv\Scripts\...` directly (avoiding older system `python` on `PATH`). When running `uvicorn`, **omit `--reload` or scope it with `--reload-dir backend`** so OneDrive metadata syncs do not trigger reload storms. If `pip install` hits a transient `WinError 32` file lock inside `.venv\`, pause OneDrive sync briefly and re-run the install.

### 1. Install Backend Packages & Playwright Chromium

```powershell
.\.venv\Scripts\pip.exe install -r backend\requirements.txt
.\.venv\Scripts\playwright.exe install chromium
```

### 2. Start Local Ollama

```powershell
ollama serve
ollama pull qwen3.5
```

### 3. Start the FastAPI Backend

```powershell
.\.venv\Scripts\python.exe -m uvicorn backend.app.main:app --reload-dir backend --host 127.0.0.1 --port 8000
```

Interactive OpenAPI docs and JSON Schemas: `http://127.0.0.1:8000/docs` and `http://127.0.0.1:8000/openapi.json`.

### 4. Build & Load the Chrome MV3 Extension

```powershell
cd extension
npm install
npm run build
```

1. Open `chrome://extensions` and enable **Developer mode**.
2. Click **Load unpacked** and select `extension/` (or click **Reload** after rebuilding).
3. Open and reload any normal `http://` or `https://` tab, then click the **Universal AI Assistant** icon to open the side panel.
4. Use **Goal or question** -> **Run Agent** (or **Read page** / **Action Runner (Debug)** directly below).

## API Endpoints

- `GET /health` -> `HealthResponse` (`{"status": "ok"}`)
- `POST /echo` -> `EchoResponse` (`{"reply": "Echo: <message>"}`)
- `POST /crawl` -> Crawls one domain politely, saves `sitemap.json`, `chunks.json`, and `chroma/` under `backend/data/indexes/<domain>/` (gitignored).
- `POST /ask` -> Hybrid dense + BM25 grounded Q&A returning `[1]`/`[2]` URL citations or `"I could not find this on the site"` when below `confidence_threshold` (`404` if domain is not yet crawled).
- `POST /agent/step` -> Routes intent and executes one bounded planning step returning `act`, `confirm`, `answer`, `clarify`, or `stop`.

Example crawl + ask commands:

```powershell
Invoke-RestMethod -Uri "http://127.0.0.1:8000/crawl" -Method Post -ContentType "application/json" -Body '{"url":"https://example.com/","max_depth":1,"max_pages":10}'
Invoke-RestMethod -Uri "http://127.0.0.1:8000/ask" -Method Post -ContentType "application/json" -Body '{"domain":"example.com","question":"What is this site about?"}'
```

## Evaluation Harness (Phase 5)

Run the offline evaluation suite (measures intent router accuracy, RAG `hit@k`/citations/abstention, prompt-injection resilience, sensitive-field blocking/redaction, confirmation gates, and schema strictness without touching `backend/data/`):

```powershell
.\.venv\Scripts\python.exe -m backend.eval.run_eval
```

By default, reports are written to `backend/eval/report.md` and `backend/eval/report.json`. Optional flags:

- `--use-real-embedder` — benchmark with local `sentence-transformers` (`EMBEDDING_MODEL`) instead of the offline `HashEmbedder`
- `--no-write` — print Markdown summary to stdout only
- `--output-md <path>` / `--output-json <path>` — write reports to custom paths
- `--min-router-accuracy <0..1>` — exit non-zero if router accuracy falls below threshold (default `0.90`)

## Run All Tests

```powershell
# Backend (pytest, 100% offline with fake LLM/embedder + real ChromaDB in tmp_path)
.\.venv\Scripts\pytest.exe -v

# Extension (typecheck + tsc + esbuild bundle + node --test)
npm --prefix extension run typecheck
npm --prefix extension test
```

## Safety & Trust Guarantees

- **Page content is untrusted data**: scripts/styles/iframes are stripped before indexing, prompt inputs fence `page_map` and chunks in `<untrusted_page_map>` / `<untrusted_site_chunks>` (neutralizing closing tags), and the side panel renders all text exclusively via `textContent` (never `innerHTML`).
- **Sensitive-field protection**: password, OTP/2FA, and payment/card values are completely omitted from `PageMap`, excluded from `sitemap.json`, rejected by `PageMap` schemas if present, and hard-blocked from `type`/`select` in both the executor and planner.
- **Action & crawl bounds**: single-domain crawling with `robots.txt`, polite delay, `max_depth`, and `max_pages`; `http:`/`https:` scheme guards and default same-origin `navigate`; hard `max_steps` limit; explicit confirmation gate (`status="confirm"`) for destructive/submit-like and cross-origin actions.
- **Git hygiene**: `.gitignore` excludes `.venv/`, `node_modules/`, `extension/dist/`, `backend/data/`, `.pytest_cache/`, `__pycache__/`, and `.env*` (except `.env.example`).
