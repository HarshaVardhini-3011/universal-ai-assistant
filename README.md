# Universal AI Assistant (Phase 0 + Phase 1 + Phase 2 + Phase 3)

Local-first universal website assistant built incrementally following [AGENTS.md](AGENTS.md):

- `backend/` — Local Python FastAPI server with strict Pydantic v2 JSON schemas (`Echo`, `PageMap`, `ActionRequest`/`ActionResult`, `CrawlRequest`/`CrawlResponse`, `AskRequest`/`AskResponse`), single-domain Playwright crawler, ChromaDB + BM25 hybrid retrieval, and endpoints `GET /health`, `POST /echo`, `POST /crawl`, `POST /ask`.
- `extension/` — Chrome MV3 side panel extension and content script in TypeScript (`tsc` + `esbuild` bundle for `dist/content.js`).
- `tests/` — `pytest` suite covering endpoints, schemas, crawler rules, chunking, hybrid retrieval, citations, and abstention.
- `extension/tests/` — `node --test` suite covering the API client, DOM extractor, redaction, `MutationObserver`, action executor, stale-ID handling, and runtime schema guards.

Phase 4 features (intent router, Ollama/LLM planner loop) are intentionally **not** started here.

## Prerequisites

- Python 3.12 (`.venv/` in this workspace)
- Node.js & npm
- Google Chrome

## 1. Backend Setup & Run (including Phase 3)

Install local-only backend packages into `.venv` and download Playwright Chromium:

```powershell
.\.venv\Scripts\pip.exe install -r backend\requirements.txt
.\.venv\Scripts\playwright.exe install chromium
```

Start the FastAPI server locally:

```powershell
.\.venv\Scripts\python.exe -m uvicorn backend.app.main:app --reload --host 127.0.0.1 --port 8000
```

Interactive OpenAPI docs and generated JSON Schemas:

- `http://127.0.0.1:8000/docs`
- `http://127.0.0.1:8000/openapi.json`

### Phase 3 Crawler & Retrieval Usage

1. **Crawl and index a single domain (`POST /crawl`)**:

```powershell
Invoke-RestMethod -Uri "http://127.0.0.1:8000/crawl" -Method Post -ContentType "application/json" -Body '{"url":"https://example.com/","max_depth":1,"max_pages":10,"delay_seconds":0.5,"respect_robots":true}'
```

Artifacts are saved locally (gitignored) under `backend/data/indexes/<domain>/`:

- `sitemap.json` — crawled pages, titles, URLs, outgoing links, and form metadata (never input values)
- `chunks.json` — overlapping chunks with `url`, `title`, and `chunk_index` for BM25 persistence
- `chroma/` — domain-keyed ChromaDB persistent collection using local `sentence-transformers` embeddings (`all-MiniLM-L6-v2` by default; override with `EMBEDDING_MODEL`)

2. **Ask a grounded question (`POST /ask`)**:

```powershell
Invoke-RestMethod -Uri "http://127.0.0.1:8000/ask" -Method Post -ContentType "application/json" -Body '{"domain":"example.com","question":"What is this site about?","top_k":5,"confidence_threshold":0.35}'
```

- Answers are extracted strictly from retrieved site chunks with `[1]`, `[2]` citations pointing to source URLs.
- If no chunk meets `confidence_threshold`, `POST /ask` returns `"I could not find this on the site"` with `abstained: true`.
- If the domain has not been crawled yet, `POST /ask` returns `404` prompting you to run `POST /crawl` first.

### Safety Guarantees

- **Page content is untrusted data**: scripts/styles/iframes are stripped before chunking, form values are never captured in `sitemap.json`, and the side panel renders all text with `textContent` (never `innerHTML`).
- **Redaction**: values from password, OTP/2FA, and payment/card fields are omitted from `PageMap` and blocked by `type`.
- **Navigation & crawling**: single-domain lock (exact normalized host + port), `robots.txt` compliance, polite delay, `max_depth`/`max_pages` caps, `http`/`https` schemes only, and safe domain path resolution preventing path traversal.
- **CORS**: allows `chrome-extension://*` origins only (`allow_credentials=False`).

## 2. Extension Build, Load & Usage (Phase 1 + Phase 2)

```powershell
cd extension
npm install
npm run build
```

1. Open `chrome://extensions`, enable **Developer mode**, click **Load unpacked** and select `extension/` (or click **Reload**).
2. Reload any normal `http://` or `https://` page, open the **Universal AI Assistant** side panel, click **Read page**, and use **Action Runner (Debug)** to test actions (`highlight`, `scroll`, `click`, `type`, `select`, `navigate`) by temporary element ID (e.g. `e1`).

## 3. Run Tests

Backend tests (`pytest`, offline and fast using real ChromaDB in `tmp_path` + deterministic fake embedder):

```powershell
.\.venv\Scripts\pytest.exe -v
```

Extension tests (`node --test`):

```powershell
cd extension
npm test
```
