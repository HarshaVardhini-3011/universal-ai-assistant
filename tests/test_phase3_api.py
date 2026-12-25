"""API and Pydantic schema contract tests for Phase 3 POST /crawl and POST /ask."""

from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from backend.app import main as main_module
from backend.app.crawler import CrawledPage, CrawlOutput
from backend.app.retriever import ABSTAIN_MESSAGE
from backend.app.schemas import (
    AskRequest,
    AskResponse,
    CrawlRequest,
    CrawlResponse,
    SiteMap,
)

client = TestClient(main_module.app)


@pytest.mark.parametrize(
    "payload",
    [
        {"url": "ftp://example.com"},
        {"url": "javascript:alert(1)"},
        {"url": "/relative-only"},
        {"url": "https://example.com", "max_depth": 6},
        {"url": "https://example.com", "max_pages": 0},
        {"url": "https://example.com", "delay_seconds": -1.0},
        {"url": "https://example.com", "extra": True},
    ],
)
def test_crawl_request_rejects_invalid_payloads(payload: dict[str, Any]) -> None:
    with pytest.raises(ValidationError):
        CrawlRequest.model_validate(payload)


@pytest.mark.parametrize(
    "payload",
    [
        {"domain": "   ", "question": "hi"},
        {"domain": "example.com", "question": "   "},
        {"domain": "example.com", "question": "hi", "top_k": 0},
        {"domain": "example.com", "question": "hi", "confidence_threshold": 1.5},
        {"domain": "example.com", "question": "hi", "extra": "forbidden"},
    ],
)
def test_ask_request_rejects_invalid_payloads(payload: dict[str, Any]) -> None:
    with pytest.raises(ValidationError):
        AskRequest.model_validate(payload)


def test_phase3_schemas_forbid_extra_fields() -> None:
    for model in (CrawlRequest, CrawlResponse, AskRequest, AskResponse):
        assert model.model_json_schema().get("additionalProperties") is False


def test_post_crawl_returns_structured_crawl_response(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    sitemap_path = tmp_path / "example.com" / "sitemap.json"
    fake_page = CrawledPage(
        url="https://example.com/",
        title="Example Home",
        depth=0,
        text="Refunds are available within 30 days.",
        outgoing_links=[],
        forms=[],
    )
    fake_output = CrawlOutput(
        domain="example.com",
        start_url="https://example.com/",
        sitemap=SiteMap(
            domain="example.com",
            start_url="https://example.com/",
            crawled_at="2026-12-25T08:40:00Z",
            pages=[],
        ),
        pages=[fake_page],
        pages_skipped_robots=2,
        sitemap_path=sitemap_path,
    )

    monkeypatch.setattr(main_module, "crawl_site", lambda *args, **kwargs: fake_output)
    monkeypatch.setattr(main_module, "index_domain_pages", lambda *args, **kwargs: 1)

    response = client.post(
        "/crawl",
        json={"url": "https://example.com/", "max_depth": 1, "max_pages": 5},
    )
    assert response.status_code == 200
    parsed = CrawlResponse.model_validate(response.json())
    assert parsed.domain == "example.com"
    assert parsed.pages_crawled == 1
    assert parsed.pages_skipped_robots == 2
    assert parsed.chunks_indexed == 1


def test_post_ask_returns_cited_answer_abstention_and_404(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fake_answer_cited(domain: str, question: str, **kwargs: Any) -> AskResponse:
        return AskResponse(
            domain=domain,
            question=question,
            answer="Refunds are available within 30 days. [1]",
            abstained=False,
            confidence=0.72,
            citations=[{"id": 1, "url": "https://example.com/refunds", "title": "Refunds"}],
            chunks=[],
        )

    monkeypatch.setattr(main_module, "answer_question", fake_answer_cited)
    ok_res = client.post(
        "/ask",
        json={"domain": "example.com", "question": "What is the refund policy?"},
    )
    assert ok_res.status_code == 200
    parsed_ok = AskResponse.model_validate(ok_res.json())
    assert parsed_ok.abstained is False
    assert parsed_ok.citations[0].url == "https://example.com/refunds"

    def fake_answer_abstain(domain: str, question: str, **kwargs: Any) -> AskResponse:
        return AskResponse(
            domain=domain,
            question=question,
            answer=ABSTAIN_MESSAGE,
            abstained=True,
            confidence=0.12,
            citations=[],
            chunks=[],
        )

    monkeypatch.setattr(main_module, "answer_question", fake_answer_abstain)
    abstain_res = client.post(
        "/ask",
        json={"domain": "example.com", "question": "What is Neptune's mass?"},
    )
    assert abstain_res.status_code == 200
    parsed_abstain = AskResponse.model_validate(abstain_res.json())
    assert parsed_abstain.abstained is True
    assert parsed_abstain.answer == ABSTAIN_MESSAGE

    def fake_missing(domain: str, question: str, **kwargs: Any) -> AskResponse:
        raise FileNotFoundError(f"No chunks index found for domain '{domain}'")

    monkeypatch.setattr(main_module, "answer_question", fake_missing)
    missing_res = client.post(
        "/ask",
        json={"domain": "unknown.example", "question": "Anything?"},
    )
    assert missing_res.status_code == 404
    assert "POST /crawl" in missing_res.json()["detail"]
