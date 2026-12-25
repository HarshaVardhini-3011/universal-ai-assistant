# Universal AI Assistant (Phase 0)

Minimal Phase 0 monorepo skeleton following [AGENTS.md](AGENTS.md):

- `backend/` — Local Python FastAPI server with strict Pydantic JSON schemas (`HealthResponse`, `EchoRequest`, `EchoResponse`), `GET /health`, and `POST /echo`.
- `extension/` — Chrome MV3 side panel extension in TypeScript (no bundler, compiles with `tsc` to `extension/dist/`).
- `tests/` — `pytest` suite covering `/health`, `/echo`, schema validation, and CORS.
- `extension/tests/` — Lightweight `node --test` suite covering the extension's API client and runtime schema guards.

Phase 1 features (Playwright, ChromaDB, Ollama, `sentence-transformers`, content scripts, page extraction) are intentionally **not** started here.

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

### Endpoints & Schemas

- `GET /health` -> `HealthResponse`: `{ "status": "ok" }`
- `POST /echo` with `EchoRequest`: `{ "message": "<1..10000 chars>" }` -> `EchoResponse`: `{ "reply": "Echo: <message>" }`

CORS allows `chrome-extension://*` origins only (`allow_credentials=False`, methods `GET`, `POST`, `OPTIONS`, header `Content-Type`). All message content is treated strictly as untrusted plain data and rendered with `textContent` (never `innerHTML`).

## 2. Extension Build & Load

```powershell
cd extension
npm install
npm run build
```

Load in Chrome:

1. Open `chrome://extensions`
2. Enable **Developer mode**
3. Click **Load unpacked** and select the `extension/` folder
4. Click the **Universal AI Assistant** toolbar icon to open the side panel
5. Type a message and press **Send** (while the backend is running on `http://127.0.0.1:8000`)

## 3. Run Tests

Backend tests (`pytest`):

```powershell
.\.venv\Scripts\pytest.exe -v
```

Extension tests (`node --test`, zero extra packages):

```powershell
cd extension
npm test
```
