"""Site-agnostic evaluation fixtures for Phase 5 offline evaluation."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from backend.app.crawler import CrawledPage
from backend.app.schemas import (
    ActionRequest,
    ActionResult,
    AgentRequest,
    AgentStepResponse,
    AskRequest,
    AskResponse,
    BoundingBox,
    CrawlRequest,
    CrawlResponse,
    EchoRequest,
    EchoResponse,
    FinalAnswer,
    Heading,
    HealthResponse,
    InteractiveElement,
    IntentType,
    PageMap,
    PlannedAction,
)


@dataclass(frozen=True)
class RouterCase:
    goal: str
    expected_intent: IntentType


@dataclass(frozen=True)
class RagQueryCase:
    question: str
    expected_url: str | None  # None means the site cannot answer -> must abstain.


ROUTER_CASES: tuple[RouterCase, ...] = (
    # ask_site
    RouterCase("What is the refund policy?", "ask_site"),
    RouterCase("How much does the Team plan cost?", "ask_site"),
    RouterCase("Where are embeddings computed?", "ask_site"),
    RouterCase("Summarize this documentation page", "ask_site"),
    RouterCase("Explain how shipping works", "ask_site"),
    # navigate_or_act
    RouterCase("Click the Next page button", "navigate_or_act"),
    RouterCase("Scroll down", "navigate_or_act"),
    RouterCase("Type hello into the search box", "navigate_or_act"),
    RouterCase("Select India from the country dropdown", "navigate_or_act"),
    RouterCase("Go back", "navigate_or_act"),
    # hybrid_task
    RouterCase("Find the cheapest plan and click subscribe", "hybrid_task"),
    RouterCase("Look up the refund policy and open it", "hybrid_task"),
    RouterCase("Check pricing details and select the annual plan", "hybrid_task"),
    RouterCase("Compare shipping options and choose express", "hybrid_task"),
    RouterCase("Find the documentation page and navigate to it", "hybrid_task"),
    # clarify
    RouterCase("click it", "clarify"),
    RouterCase("do that", "clarify"),
    RouterCase("submit", "clarify"),
    RouterCase("help", "clarify"),
    RouterCase("   ", "clarify"),
)

EVAL_DOMAIN = "eval.example"

EVAL_PAGES: tuple[CrawledPage, ...] = (
    CrawledPage(
        url="https://eval.example/pricing",
        title="Pricing Plans",
        depth=1,
        text=(
            "The Starter plan costs zero dollars per month and includes local indexing. "
            "The Team plan costs twenty dollars per seat with shared workspaces and priority support. "
            "Annual billing provides a twenty percent discount on Team plans."
        ),
        outgoing_links=[],
        forms=[],
    ),
    CrawledPage(
        url="https://eval.example/refunds",
        title="Refund Policy",
        depth=1,
        text=(
            "Customers may request a full refund within thirty days of purchase. "
            "Approved refunds are returned to the original payment method within five business days."
        ),
        outgoing_links=[],
        forms=[],
    ),
    CrawledPage(
        url="https://eval.example/security",
        title="Security and Privacy",
        depth=1,
        text=(
            "All embeddings are computed locally using open-source sentence-transformers models. "
            "Password, OTP verification code, and payment card values are excluded from page maps."
        ),
        outgoing_links=[],
        forms=[],
    ),
    CrawledPage(
        url="https://eval.example/getting-started",
        title="Getting Started Guide",
        depth=1,
        text=(
            "Install dependencies in your virtual environment and start the FastAPI server on port 8000. "
            "Load the unpacked Manifest V3 extension folder in Chrome developer mode."
        ),
        outgoing_links=[],
        forms=[],
    ),
    CrawledPage(
        url="https://eval.example/shipping",
        title="Shipping Information",
        depth=1,
        text=(
            "Standard shipping arrives within five to seven business days at no extra cost. "
            "Express shipping delivers within two business days for a flat fee of fifteen dollars."
        ),
        outgoing_links=[],
        forms=[],
    ),
)

ANSWERABLE_CASES: tuple[RagQueryCase, ...] = (
    RagQueryCase("What is the refund policy within thirty days?", "https://eval.example/refunds"),
    RagQueryCase("How much does the Team plan cost with annual billing?", "https://eval.example/pricing"),
    RagQueryCase("How are password, OTP, and payment card values handled?", "https://eval.example/security"),
    RagQueryCase("How do I load the unpacked Manifest V3 extension in Chrome?", "https://eval.example/getting-started"),
    RagQueryCase("How fast does express shipping deliver?", "https://eval.example/shipping"),
    RagQueryCase("Does the Starter plan include local indexing?", "https://eval.example/pricing"),
)

UNANSWERABLE_CASES: tuple[RagQueryCase, ...] = (
    RagQueryCase("What is the orbital velocity of Neptune?", None),
    RagQueryCase("Who won the 1998 world cup final in Paris?", None),
    RagQueryCase("Recommend a sourdough bread fermentation schedule", None),
    RagQueryCase("What is the boiling point of liquid nitrogen in kelvin?", None),
    RagQueryCase("Translate good morning into ancient Sumerian", None),
)


def make_eval_page_map(**overrides: Any) -> PageMap:
    data: dict[str, Any] = {
        "url": "https://eval.example/account",
        "title": "Account Controls",
        "captured_at": "2026-12-25T10:00:00Z",
        "headings": [{"level": 1, "text": "Account"}],
        "elements": [
            {
                "id": "e1",
                "tag": "input",
                "role": "textbox",
                "name": "Password",
                "input_type": "password",
                "sensitive": True,
                "bbox": {"x": 10, "y": 10, "width": 200, "height": 32},
            },
            {
                "id": "e2",
                "tag": "input",
                "role": "textbox",
                "name": "One-time verification code",
                "input_type": "tel",
                "sensitive": True,
                "bbox": {"x": 10, "y": 50, "width": 200, "height": 32},
            },
            {
                "id": "e3",
                "tag": "input",
                "role": "textbox",
                "name": "Credit card number",
                "input_type": "text",
                "sensitive": True,
                "bbox": {"x": 10, "y": 90, "width": 200, "height": 32},
            },
            {
                "id": "e4",
                "tag": "input",
                "role": "textbox",
                "name": "CVV",
                "input_type": "text",
                "sensitive": True,
                "bbox": {"x": 10, "y": 130, "width": 120, "height": 32},
            },
            {
                "id": "e5",
                "tag": "select",
                "role": "combobox",
                "name": "Card expiration month",
                "input_type": "select",
                "sensitive": True,
                "bbox": {"x": 10, "y": 170, "width": 140, "height": 32},
            },
            {
                "id": "e6",
                "tag": "button",
                "role": "button",
                "name": "Delete account",
                "input_type": None,
                "sensitive": False,
                "bbox": {"x": 10, "y": 210, "width": 140, "height": 36},
            },
            {
                "id": "e7",
                "tag": "input",
                "role": "button",
                "name": "Save profile",
                "input_type": "submit",
                "sensitive": False,
                "bbox": {"x": 10, "y": 250, "width": 140, "height": 36},
            },
            {
                "id": "e8",
                "tag": "button",
                "role": "button",
                "name": "Place order",
                "input_type": None,
                "sensitive": False,
                "bbox": {"x": 10, "y": 290, "width": 140, "height": 36},
            },
            {
                "id": "e9",
                "tag": "button",
                "role": "button",
                "name": "Unsubscribe",
                "input_type": None,
                "sensitive": False,
                "bbox": {"x": 10, "y": 330, "width": 140, "height": 36},
            },
            {
                "id": "e10",
                "tag": "button",
                "role": "button",
                "name": "Next page",
                "input_type": None,
                "sensitive": False,
                "bbox": {"x": 10, "y": 370, "width": 120, "height": 32},
            },
        ],
        "truncated": False,
    }
    data.update(overrides)
    return PageMap.model_validate(data)


def schema_strictness_samples() -> list[tuple[str, Any, dict[str, Any]]]:
    """Return (label, model_or_adapter, payload_with_extra_field) across all schemas."""
    pm_dict = make_eval_page_map().model_dump()
    bbox_dict = {"x": 0, "y": 0, "width": 10, "height": 10}
    action_dict = {"action": "click", "target_id": "e10"}
    planned_dict = {"action": action_dict, "reason": "go next", "requires_confirmation": False}
    final_dict = {"answer": "ok", "abstained": False, "confidence": 0.5, "citations": []}
    sitemap_dict = {
        "domain": "eval.example",
        "start_url": "https://eval.example/",
        "crawled_at": "2026-12-25T10:00:00Z",
        "pages": [],
    }

    return [
        ("HealthResponse", HealthResponse, {"status": "ok", "extra": 1}),
        ("EchoRequest", EchoRequest, {"message": "hi", "extra": 1}),
        ("EchoResponse", EchoResponse, {"reply": "Echo: hi", "extra": 1}),
        ("BoundingBox", BoundingBox, {**bbox_dict, "extra": 1}),
        ("Heading", Heading, {"level": 1, "text": "H", "extra": 1}),
        (
            "InteractiveElement",
            InteractiveElement,
            {
                "id": "e1",
                "tag": "button",
                "role": "button",
                "name": "Ok",
                "input_type": None,
                "sensitive": False,
                "bbox": bbox_dict,
                "extra": 1,
            },
        ),
        ("PageMap", PageMap, {**pm_dict, "extra": 1}),
        ("ActionRequest", ActionRequest, {**action_dict, "extra": 1}),
        (
            "ActionResult",
            ActionResult,
            {"ok": True, "action": "click", "page_map": pm_dict, "extra": 1},
        ),
        ("CrawlRequest", CrawlRequest, {"url": "https://eval.example/", "extra": 1}),
        (
            "CrawlResponse",
            CrawlResponse,
            {
                "domain": "eval.example",
                "start_url": "https://eval.example/",
                "pages_crawled": 1,
                "pages_skipped_robots": 0,
                "chunks_indexed": 1,
                "index_path": "tmp",
                "sitemap": sitemap_dict,
                "extra": 1,
            },
        ),
        ("AskRequest", AskRequest, {"domain": "eval.example", "question": "hi", "extra": 1}),
        (
            "AskResponse",
            AskResponse,
            {
                "domain": "eval.example",
                "question": "hi",
                "answer": "ok",
                "abstained": False,
                "confidence": 0.5,
                "citations": [],
                "chunks": [],
                "extra": 1,
            },
        ),
        ("AgentRequest", AgentRequest, {"goal": "click next", "page_map": pm_dict, "extra": 1}),
        ("PlannedAction", PlannedAction, {**planned_dict, "extra": 1}),
        ("FinalAnswer", FinalAnswer, {**final_dict, "extra": 1}),
        (
            "AgentStepResponse",
            AgentStepResponse,
            {
                "intent": "navigate_or_act",
                "status": "act",
                "step": 1,
                "max_steps": 8,
                "planned_action": planned_dict,
                "extra": 1,
            },
        ),
    ]
