# Universal AI Assistant (Phase 0 – Phase 4)

Local-first universal website assistant built incrementally following [AGENTS.md](AGENTS.md):

- `backend/` — Local Python FastAPI server with strict Pydantic v2 JSON schemas (`Echo`, `PageMap`, `ActionRequest`/`ActionResult`, `CrawlRequest`/`CrawlResponse`, `AskRequest`/`AskResponse`, `AgentRequest`/`PlannedAction`/`FinalAnswer`/`AgentStepResponse`), single-domain Playwright crawler, ChromaDB + BM25 hybrid retrieval, intent router, and local Ollama JSON planner loop.
- `extension/` — Chrome MV3 side panel extension and content script in TypeScript (`tsc` + `esbuild` bundle for `dist/content.js`).
- `tests/` — `pytest` suite covering endpoints, schemas, crawler rules, chunking, hybrid retrieval, citations/abstention, Ollama client, intent router, prompt-injection fencing, sensitive blocking, confirmation gates, and max-step bounds.
- `extension/tests/` — `node --test` suite covering the API client, DOM extractor, redaction, `MutationObserver`, action executor, stale-ID handling, and agent step guards.

Phase 5 features (evaluation harness / polish pass) are intentionally **not** started here.

## Prerequisites

- Python 3.12 (`.venv/` in this workspace)
- Node.js & npm
- Google Chrome
- [Ollama](https://ollama.com/) installed locally (no paid APIs)

## 1. Local Ollama Setup (Phase 4)

Start Ollama and pull a local Qwen3.5 model:

```powershell
ollama serve
ollama pull qwen3.5
```

Optional environment variables for the backend:

- `OLLAMA_BASE_URL` (default `http://127.0.0.1:11434`)
- `OLLAMA_MODEL` (default `qwen3.5`)
- `OLLAMA_TIMEOUT_SECONDS` (default `60`)
- `EMBEDDING_MODEL` (default `all-MiniLM-L6-v2`)

## 2. Backend Setup & Run

Install local-only backend packages into `.venv` and download Playwright Chromium:

```powershell
.\.venv\Scripts\pip.exe install -r backend\requirements.txt
.\.venv\Scripts\playwright.exe install chromium
```

Start the FastAPI server locally:

```powershell
.\.venv\Scripts\python.exe -m uvicorn backend.app.main:app --reload --host 127.0.0.1 --port 8000
```

Interactive OpenAPI docs and JSON Schemas: `http://127.0.0.1:8000/docs` and `http://127.0.0.1:8000/openapi.json`.

### Key Endpoints

- `GET /health` & `POST /echo` (Phase 0)
- `POST /crawl` (Phase 3) — single-domain crawl respecting `robots.txt`, polite delay, `max_depth`, and `max_pages`; saves `sitemap.json`, `chunks.json`, and ChromaDB index under `backend/data/indexes/<domain>/`.
- `POST /ask` (Phase 3) — hybrid dense + BM25 grounded Q&A returning `[1]`/`[2]` URL citations or `"I could not find this on the site"` when below `confidence_threshold` (`404` if domain is not yet indexed).
- `POST /agent/step` (Phase 4) — routes intent (`ask_site`, `navigate_or_act`, `hybrid_task`, `clarify`) and returns one strict validated step (`act`, `confirm`, `answer`, `clarify`, or `stop`) bounded by `max_steps`.

### Safety Guarantees

- **Page content is untrusted data**: prompt inputs wrap `page_map` and retrieved chunks in `<untrusted_page_map>` / `<untrusted_site_chunks>` delimiters (neutralizing literal closing tags) and instruct the model to ignore embedded directives.
- **Hard server-side guards**: unknown `target_id`s fail closed (`stop`), `type`/`select` on sensitive fields (password, OTP/2FA, payment/card) are blocked regardless of LLM output, and destructive/submit-like or cross-origin actions pause with `status="confirm"` until explicitly confirmed by the user.
- **Safe rendering**: side panel renders all text, traces, and abstentions via `textContent` (never `innerHTML`), and citation links accept only `http:` / `https:` URLs.
- **CORS**: allows `chrome-extension://*` origins only (`allow_credentials=False`).

## 3. Extension Build, Load & Phase 4 Usage

```powershell
cd extension
npm install
npm run build
```

1. Open `chrome://extensions`, enable **Developer mode**, and click **Reload** (or **Load unpacked** -> select `extension/`).
2. Open and reload any normal `http://` or `https://` tab, then open the **Universal AI Assistant** side panel.
3. Enter a question or task in **Goal or question** and click **Run Agent**:
   - Site questions route to `ask_site` and render cited answers or abstention.
   - Multi-step actions execute via the Phase 2 executor, re-read a fresh `PageMap`, and stop at `max_steps` (or when you click **Stop**).
   - Destructive/submit-like actions pause for **Confirm & Continue** / **Cancel**.
4. **Read page** and **Action Runner (Debug)** remain available directly below.

## 4. Run Tests

Backend tests (`pytest`, 100% offline using fake LLM/embedder + real ChromaDB in `tmp_path`):

```powershell
.\.venv\Scripts\pytest.exe -v
```

Extension tests (`node --test`):

```powershell
cd extension
npm test
```
