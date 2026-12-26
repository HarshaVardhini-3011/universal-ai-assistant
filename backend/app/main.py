"""FastAPI backend exposing echo, crawl/ask, sync agent step, and async job endpoints."""

from __future__ import annotations

import anyio
from fastapi import FastAPI, Header, HTTPException
from fastapi.middleware.cors import CORSMiddleware

from backend.app.crawler import crawl_site
from backend.app.indexer import index_domain_pages
from backend.app.jobs import default_job_manager
from backend.app.ollama_client import OllamaError
from backend.app.planner import run_agent_step
from backend.app.retriever import answer_question
from backend.app.schemas import (
    AgentJobCreated,
    AgentJobStatus,
    AgentRequest,
    AgentStepResponse,
    AskRequest,
    AskResponse,
    CrawlRequest,
    CrawlResponse,
    EchoRequest,
    EchoResponse,
    HealthResponse,
)

app = FastAPI(
    title="Universal AI Assistant API",
    version="0.4.3",
    description="Local FastAPI backend with echo, crawler/retrieval, and persistent idempotent async Ollama agent planner.",
)

app.add_middleware(
    CORSMiddleware,
    allow_origin_regex=r"^chrome-extension://.*$",
    allow_credentials=False,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["Content-Type", "Idempotency-Key"],
)


@app.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    """Return service health status."""
    return HealthResponse(status="ok")


@app.post("/echo", response_model=EchoResponse)
def echo(payload: EchoRequest) -> EchoResponse:
    """Echo back the received message strictly as plain data."""
    return EchoResponse(reply=f"Echo: {payload.message}")


def _run_crawl_and_index(payload: CrawlRequest) -> CrawlResponse:
    output = crawl_site(
        payload.url,
        max_depth=payload.max_depth,
        max_pages=payload.max_pages,
        delay_seconds=payload.delay_seconds,
        respect_robots=payload.respect_robots,
    )
    chunks_indexed = index_domain_pages(output.domain, output.pages)
    index_dir = str(output.sitemap_path.parent) if output.sitemap_path else ""
    return CrawlResponse(
        domain=output.domain,
        start_url=output.start_url,
        pages_crawled=len(output.pages),
        pages_skipped_robots=output.pages_skipped_robots,
        chunks_indexed=chunks_indexed,
        index_path=index_dir,
        sitemap=output.sitemap,
    )


@app.post("/crawl", response_model=CrawlResponse)
async def crawl(payload: CrawlRequest) -> CrawlResponse:
    """Crawl a single domain politely with Playwright and index chunks locally."""
    try:
        return await anyio.to_thread.run_sync(_run_crawl_and_index, payload)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/ask", response_model=AskResponse)
async def ask(payload: AskRequest) -> AskResponse:
    """Answer strictly from indexed site chunks with citations or abstain."""
    try:
        return await anyio.to_thread.run_sync(
            lambda: answer_question(
                payload.domain,
                payload.question,
                top_k=payload.top_k,
                confidence_threshold=payload.confidence_threshold,
            )
        )
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=f"{exc}. Run POST /crawl first.") from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post(
    "/agent/step",
    response_model=AgentStepResponse,
    response_model_exclude_none=True,
)
async def agent_step(payload: AgentRequest) -> AgentStepResponse:
    """Run one bounded intent-routed planning step via local Ollama."""
    try:
        return await anyio.to_thread.run_sync(lambda: run_agent_step(payload))
    except OllamaError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post(
    "/agent/step/async",
    status_code=202,
    response_model=AgentJobCreated,
)
def agent_step_async(
    payload: AgentRequest,
    idempotency_key: str | None = Header(default=None, alias="Idempotency-Key"),
) -> AgentJobCreated:
    """Submit a planning step as a persistent, idempotent background job."""
    try:
        submitted = default_job_manager.submit_with_meta(
            lambda: run_agent_step(payload),
            idempotency_key=idempotency_key,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return AgentJobCreated(
        job_id=submitted.job_id,
        status=submitted.status,
        reused=submitted.reused,
    )


@app.get(
    "/agent/jobs/{job_id}",
    response_model=AgentJobStatus,
    response_model_exclude_none=True,
)
def agent_job_status(job_id: str) -> AgentJobStatus:
    """Poll the status/result of a background agent planning job."""
    status = default_job_manager.get(job_id)
    if status is None:
        raise HTTPException(status_code=404, detail=f"Job '{job_id}' not found")
    return status
