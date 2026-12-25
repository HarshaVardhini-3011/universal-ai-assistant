"""Phase 0 FastAPI backend exposing GET /health and POST /echo."""

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from backend.app.schemas import EchoRequest, EchoResponse, HealthResponse

app = FastAPI(
    title="Universal AI Assistant API",
    version="0.1.0",
    description="Phase 0 skeleton API with health and echo endpoints.",
)

app.add_middleware(
    CORSMiddleware,
    allow_origin_regex=r"^chrome-extension://.*$",
    allow_credentials=False,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["Content-Type"],
)


@app.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    """Return service health status."""
    return HealthResponse(status="ok")


@app.post("/echo", response_model=EchoResponse)
def echo(payload: EchoRequest) -> EchoResponse:
    """Echo back the received message strictly as plain data."""
    return EchoResponse(reply=f"Echo: {payload.message}")
