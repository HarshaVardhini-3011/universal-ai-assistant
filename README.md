# Universal AI Assistant (Phase 0 + Phase 1 + Phase 2)

Local-first universal website assistant built incrementally following [AGENTS.md](AGENTS.md):

- `backend/` — Local Python FastAPI server with strict Pydantic v2 JSON schemas (`HealthResponse`, `EchoRequest`, `EchoResponse`, `BoundingBox`, `Heading`, `InteractiveElement`, `PageMap`, `ActionRequest`, `ActionResult`), `GET /health`, and `POST /echo`.
- `extension/` — Chrome MV3 side panel extension and content script in TypeScript. Compiles modules with `tsc` and bundles `dist/content.js` into a self-contained classic MV3 script with `esbuild`.
- `tests/` — `pytest` suite covering `/health`, `/echo`, CORS, `PageMap` schemas, and `ActionRequest`/`ActionResult` schemas.
- `extension/tests/` — Lightweight `node --test` suite covering the API client, universal DOM extraction, redaction, debounced `MutationObserver`, action executor, stale-ID handling, and runtime schema guards.

Phase 3 features (Playwright crawler, ChromaDB, Ollama/LLM planner) are intentionally **not** started here.

## Prerequisites

- Python 3.12 (`.venv/` in this workspace)
- Node.js & npm
- Google Chrome

## 1. Backend Setup & Run

Install backend dependencies into the workspace virtualenv (note: use `.venv\Scripts\...` on Windows if system `python` is older):

```powershell
.\.venv\Scripts\pip.exe install -r backend\requirements.txt
```

Start the FastAPI server locally:

```powershell
.\.venv\Scripts\python.exe -m uvicorn backend.app.main:app --reload --host 127.0.0.1 --port 8000
```

Interactive OpenAPI docs and generated JSON Schemas:

- `http://127.0.0.1:8000/docs`
- `http://127.0.0.1:8000/openapi.json`

### Schemas & Safety Guarantees

- **Echo (Phase 0)**: `GET /health` -> `HealthResponse`, `POST /echo` -> `EchoResponse`.
- **PageMap (Phase 1)**: `url`, `title`, `captured_at`, `headings` (`h1`–`h3`, max 100), `elements` (visible interactive elements with `id` `e1..eN`, `tag`, `role`, `name`, `input_type`, `sensitive`, optional `value`, `bbox`, max 300), and `truncated`.
  - Values from **password**, **OTP/2FA**, and **payment/card** fields are **omitted completely** (`sensitive: true`, no `value` key).
- **Action Engine (Phase 2)**:
  - `ActionRequest` is a strict discriminated union on `action`: `highlight`, `scroll`, `click`, `type`, `select`, `navigate`.
  - `ActionResult` returns `{ ok, action, target_id?, error?, page_map }` and **always** captures a fresh `PageMap` after every action (both success and failure).
  - Stale/unknown, detached, or newly hidden element IDs are rejected safely.
  - `type` strictly blocks password, OTP/2FA, and payment/card fields without modifying them or echoing attempted text.
  - `navigate` allows only `http:`/`https:` schemes and blocks cross-origin URLs unless `allow_cross_origin: true` is explicitly set.
  - All extracted text and results are treated strictly as untrusted data and rendered in the side panel via `textContent` (never `innerHTML`).

CORS allows `chrome-extension://*` origins only (`allow_credentials=False`, methods `GET`, `POST`, `OPTIONS`, header `Content-Type`).

## 2. Extension Build, Load & Usage (Phase 1 + Phase 2)

```powershell
cd extension
npm install
npm run build
```

Load (or reload after rebuilding) in Chrome:

1. Open `chrome://extensions`
2. Enable **Developer mode**
3. Click **Load unpacked** and select the `extension/` folder (or click **Reload** on the existing card)
4. Open any normal `http://` or `https://` page and reload it so the content script is injected
5. Click the **Universal AI Assistant** toolbar icon to open the side panel
6. Click **Read page** to extract the page summary and inspect **Raw JSON**
7. Use **Action Runner (Debug)** to execute an action (`highlight`, `scroll`, `click`, `type`, `select`, or `navigate`) by temporary element ID (e.g. `e1`), view the updated **Page summary**, and inspect **Last ActionResult JSON**

## 3. Run Tests

Backend tests (`pytest`):

```powershell
.\.venv\Scripts\pytest.exe -v
```

Extension tests (`node --test`, zero extra test packages):

```powershell
cd extension
npm test
```
