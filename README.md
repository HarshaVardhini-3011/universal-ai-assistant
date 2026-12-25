# Universal AI Assistant (Phase 0 + Phase 1)

Minimal monorepo skeleton with a universal MV3 **page reader** following [AGENTS.md](AGENTS.md):

- `backend/` — Local Python FastAPI server with strict Pydantic v2 JSON schemas (`HealthResponse`, `EchoRequest`, `EchoResponse`, `BoundingBox`, `Heading`, `InteractiveElement`, `PageMap`), `GET /health`, and `POST /echo`.
- `extension/` — Chrome MV3 side panel extension and content script in TypeScript. Compiles modules with `tsc` and bundles `dist/content.js` into a self-contained classic MV3 script with `esbuild`.
- `tests/` — `pytest` suite covering `/health`, `/echo`, CORS, and strict `PageMap` Pydantic schema validation.
- `extension/tests/` — Lightweight `node --test` suite covering the API client, universal DOM extraction, password/OTP/payment redaction, debounced `MutationObserver`, and runtime schema guards.

Phase 2 features (click/type/scroll actions, Playwright, ChromaDB, Ollama, `sentence-transformers`) are intentionally **not** started here.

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

### Schemas & Redaction Guarantees

- `GET /health` -> `HealthResponse`: `{ "status": "ok" }`
- `POST /echo` with `EchoRequest`: `{ "message": "<1..10000 chars>" }` -> `EchoResponse`: `{ "reply": "Echo: <message>" }`
- `PageMap` (shared strictly between `extension/src/types.ts` and `backend/app/schemas.py`, `extra="forbid"`):
  - `url`, `title`, `captured_at`, `headings` (`h1`–`h3`, max 100), `elements` (visible interactive elements with `id` `e1..eN`, `tag`, `role`, `name`, `input_type`, `sensitive`, optional `value`, `bbox`, max 300), and `truncated`.
  - Values from **password**, **OTP/2FA**, and **payment/card** fields are **omitted completely** (`sensitive: true`, no `value` key), and both TypeScript guards and Pydantic validators reject any sensitive element containing a value.
  - All extracted text is treated strictly as untrusted data and rendered in the side panel via `textContent` (never `innerHTML`).

CORS allows `chrome-extension://*` origins only (`allow_credentials=False`, methods `GET`, `POST`, `OPTIONS`, header `Content-Type`).

## 2. Extension Build, Load & Phase 1 Usage

```powershell
cd extension
npm install
npm run build
```

Load (or reload after rebuilding) in Chrome:

1. Open `chrome://extensions`
2. Enable **Developer mode**
3. Click **Load unpacked** and select the `extension/` folder (or click the **Reload** icon on the existing card)
4. Open any normal `http://` or `https://` page and reload it so the content script is injected
5. Click the **Universal AI Assistant** toolbar icon to open the side panel
6. Click **Read page** to extract and display the page summary (title, URL, counts, headings, and interactive elements with `[redacted]` markers for sensitive fields)
7. Expand **Raw JSON** to inspect the exact `PageMap` JSON payload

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
