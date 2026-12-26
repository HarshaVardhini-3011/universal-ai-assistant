"""Stage 6.3.1 regression tests: factual grounding, implicit single-select, live prices, Guide stemming, external links, and query embedding cache."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from backend.app.crawler import CrawledPage
from backend.app.indexer import SentenceTransformerEmbedder, index_domain_pages
from backend.app.planner import run_agent_step
from backend.app.retriever import ABSTAIN_MESSAGE
from backend.app.schemas import (
    AgentRequest,
    BoundingBox,
    Heading,
    InteractiveElement,
    PageMap,
)


class _FakeLLM:
    def __init__(self, responses: list[dict[str, Any]]) -> None:
        self._responses = list(responses)
        self.calls = 0

    def chat_json(self, *, messages: list[dict[str, str]], schema: dict[str, Any]) -> dict[str, Any]:
        idx = min(self.calls, len(self._responses) - 1)
        self.calls += 1
        return self._responses[idx]


class _FakeEmbedder:
    def __init__(self) -> None:
        self.calls = 0

    def embed(self, texts: list[str]) -> list[list[float]]:
        self.calls += 1
        return [[1.0, 0.0, 0.0] for _ in texts]


def _bbox(x: float = 0, y: float = 0, w: float = 100, h: float = 30) -> BoundingBox:
    return BoundingBox(x=x, y=y, width=w, height=h)


def _shop_page_map() -> PageMap:
    return PageMap(
        url="https://shop.example/inventory",
        title="Shop Inventory",
        captured_at="2026-12-26T00:00:00Z",
        headings=[Heading(level=1, text="Products")],
        elements=[
            InteractiveElement(
                id="e1",
                tag="select",
                role="combobox",
                name="Sort products",
                input_type="select",
                value="Name (A to Z)",
                bbox=_bbox(),
            ),
            InteractiveElement(
                id="e2",
                tag="button",
                role="button",
                name="Cart",
                bbox=_bbox(),
            ),
            InteractiveElement(
                id="e3",
                tag="button",
                role="button",
                name="Add to cart",
                context="Widget Alpha",
                price="$29.99",
                bbox=_bbox(),
            ),
            InteractiveElement(
                id="e4",
                tag="button",
                role="button",
                name="Add to cart",
                context="Widget Mini",
                price="$7.99",
                bbox=_bbox(),
            ),
            InteractiveElement(
                id="e5",
                tag="button",
                role="button",
                name="Add to cart",
                context="Widget Pro",
                price="$49.99",
                bbox=_bbox(),
            ),
            InteractiveElement(
                id="e6",
                tag="a",
                role="link",
                name="External Docs",
                is_external=True,
                bbox=_bbox(),
            ),
            InteractiveElement(
                id="e7",
                tag="a",
                role="link",
                name="Local Help",
                bbox=_bbox(),
            ),
        ],
        truncated=False,
    )


def test_p0_uncited_factual_answer_blocked_in_navigate_or_act(tmp_path: Path) -> None:
    """S63-05 regression: LLM cannot leak uncited prices inside navigate_or_act."""
    llm = _FakeLLM(
        [
            {
                "decision": "answer",
                "reason": "Answered from memory",
                "answer": 'The book "A Light in the Attic" is priced at £51.77.',
            }
        ]
    )
    req = AgentRequest(
        goal="Find the book A Light in the Attic, open it, and tell me its price.",
        page_map=PageMap(
            url="https://books.example/",
            title="Books",
            captured_at="2026-12-26T00:00:00Z",
            elements=[InteractiveElement(id="e1", tag="a", role="link", name="Catalogue", bbox=_bbox())],
        ),
        mode="act",
    )
    res = run_agent_step(req, llm=llm, base_dir=tmp_path)
    assert res.status == "answer"
    assert res.final_answer is not None
    assert res.final_answer.abstained is True
    assert res.final_answer.answer == ABSTAIN_MESSAGE
    assert res.final_answer.citations == []


def test_p0_misleading_price_rejected_even_with_qualifying_chunks(tmp_path: Path) -> None:
    """Adversarial test: qualifying chunks say £19.99, LLM fabricates £99.99 -> abstain."""
    embedder = _FakeEmbedder()
    index_domain_pages(
        "books.example",
        [
            CrawledPage(
                url="https://books.example/item",
                title="Sample Book",
                depth=0,
                text="Sample Book costs £19.99 with standard shipping policy included.",
                outgoing_links=[],
                forms=[],
            )
        ],
        base_dir=tmp_path,
        embedder=embedder,
    )
    llm = _FakeLLM(
        [
            {
                "decision": "answer",
                "reason": "Fabricated price",
                "answer": "Sample Book costs £99.99 according to the page.",
            }
        ]
    )
    req = AgentRequest(
        goal="Find Sample Book and check its price",
        page_map=PageMap(
            url="https://books.example/",
            title="Books",
            captured_at="2026-12-26T00:00:00Z",
            elements=[],
        ),
        intent_override="hybrid_task",
    )
    res = run_agent_step(req, llm=llm, base_dir=tmp_path, embedder=embedder)
    assert res.final_answer is not None
    assert res.final_answer.abstained is True
    assert res.final_answer.citations == []


def test_p0_benign_conversational_response_allowed_without_facts(tmp_path: Path) -> None:
    """Non-factual helpful text without prices/URLs/claims remains permitted."""
    llm = _FakeLLM(
        [
            {
                "decision": "answer",
                "reason": "Meta conversational guidance",
                "answer": "Tell me which section you want to explore next.",
            }
        ]
    )
    req = AgentRequest(
        goal="What should I try next?",
        page_map=PageMap(
            url="https://example.org/",
            title="Example",
            captured_at="2026-12-26T00:00:00Z",
            elements=[],
        ),
        mode="act",
    )
    res = run_agent_step(req, llm=llm, base_dir=tmp_path)
    assert res.final_answer is not None
    assert res.final_answer.abstained is False
    assert "explore next" in res.final_answer.answer


def test_p1_implicit_single_select_matches_without_llm() -> None:
    """S63-02 regression: 'Select Price (low to high)' hits single <select> deterministically."""
    llm = _FakeLLM([])
    req = AgentRequest(
        goal="Select Price (low to high)",
        page_map=_shop_page_map(),
        mode="act",
    )
    res = run_agent_step(req, llm=llm)
    assert llm.calls == 0
    assert res.status == "act"
    assert res.planned_action is not None
    assert res.planned_action.action.action == "select"
    assert res.planned_action.action.target_id == "e1"
    assert res.planned_action.action.value == "Price (low to high)"


def test_p1_implicit_select_clarifies_multiple_dropdowns_and_never_hijacks_click() -> None:
    pm = _shop_page_map()
    # Non-select target must not be hijacked to <select>.
    click_res = run_agent_step(AgentRequest(goal="Select Cart", page_map=pm, mode="act"), llm=_FakeLLM([]))
    assert click_res.status == "act"
    assert click_res.planned_action is not None
    assert click_res.planned_action.action.action == "click"
    assert click_res.planned_action.action.target_id == "e2"

    # Two <select> elements must trigger authoritative clarify (never invoke LLM).
    pm_multi = pm.model_copy(
        update={
            "elements": [
                *pm.elements,
                InteractiveElement(id="e8", tag="select", role="combobox", name="Filter category", input_type="select", bbox=_bbox()),
            ]
        }
    )
    llm = _FakeLLM([])
    ambig = run_agent_step(AgentRequest(goal="Select Price (low to high)", page_map=pm_multi, mode="act"), llm=llm)
    assert llm.calls == 0
    assert ambig.status == "clarify"
    assert "e1" in (ambig.clarification_question or "")
    assert "e8" in (ambig.clarification_question or "")


def test_p1_live_pagemap_extremum_and_named_price_queries() -> None:
    pm = _shop_page_map()
    llm = _FakeLLM([])

    cheapest = run_agent_step(AgentRequest(goal="What is the cheapest product on this page?", page_map=pm), llm=llm)
    assert cheapest.status == "answer"
    assert cheapest.final_answer is not None
    assert "Widget Mini" in cheapest.final_answer.answer
    assert "$7.99" in cheapest.final_answer.answer

    highest = run_agent_step(AgentRequest(goal="Which item has the highest price?", page_map=pm), llm=llm)
    assert highest.status == "answer"
    assert highest.final_answer is not None
    assert "Widget Pro" in highest.final_answer.answer
    assert "$49.99" in highest.final_answer.answer

    named = run_agent_step(AgentRequest(goal="What is the price of Widget Alpha?", page_map=pm), llm=llm)
    assert named.status == "answer"
    assert named.final_answer is not None
    assert "$29.99" in named.final_answer.answer
    assert llm.calls == 0


def test_p1_live_pagemap_price_handles_ties_and_mixed_currencies() -> None:
    tied_pm = PageMap(
        url="https://shop.example/",
        title="Tied",
        captured_at="2026-12-26T00:00:00Z",
        elements=[
            InteractiveElement(id="e1", tag="button", role="button", name="Add", context="Item A", price="$10.00", bbox=_bbox()),
            InteractiveElement(id="e2", tag="button", role="button", name="Add", context="Item B", price="$10.00", bbox=_bbox()),
        ],
    )
    res_tie = run_agent_step(AgentRequest(goal="What is the cheapest item?", page_map=tied_pm))
    assert res_tie.final_answer is not None
    assert "tie" in res_tie.final_answer.answer.lower()
    assert "Item A" in res_tie.final_answer.answer and "Item B" in res_tie.final_answer.answer

    mixed_pm = PageMap(
        url="https://shop.example/",
        title="Mixed",
        captured_at="2026-12-26T00:00:00Z",
        elements=[
            InteractiveElement(id="e1", tag="button", role="button", name="Add", context="Item A", price="$10.00", bbox=_bbox()),
            InteractiveElement(id="e2", tag="button", role="button", name="Add", context="Item B", price="£9.00", bbox=_bbox()),
        ],
    )
    res_mix = run_agent_step(AgentRequest(goal="What is the cheapest item?", page_map=mixed_pm))
    assert res_mix.status == "clarify"
    assert "currencies" in (res_mix.clarification_question or "").lower()


def test_p2_guide_mode_light_stemming_matches_new_for_newest() -> None:
    """S63-07 regression: Guide Mode finds 'new' when asked about 'newest stories' without executing."""
    pm = PageMap(
        url="https://forum.example/",
        title="Forum",
        captured_at="2026-12-26T00:00:00Z",
        elements=[
            InteractiveElement(id="e1", tag="a", role="link", name="new", bbox=_bbox()),
            InteractiveElement(id="e2", tag="a", role="link", name="past", bbox=_bbox()),
        ],
    )
    res = run_agent_step(AgentRequest(goal="How do I view the newest stories?", page_map=pm, mode="guide"))
    assert res.status == "guide"
    assert res.planned_action is None
    assert res.guide_steps is not None
    assert res.guide_steps[0].target_id == "e1"


def test_p2_external_link_requires_confirmation_while_same_origin_does_not() -> None:
    """S63-09 regression: clicking is_external=True link requires confirmation."""
    pm = _shop_page_map()
    ext = run_agent_step(AgentRequest(goal="Click External Docs", page_map=pm, mode="act"), llm=_FakeLLM([]))
    assert ext.status == "confirm"
    assert ext.planned_action is not None
    assert ext.planned_action.requires_confirmation is True
    assert "external link" in (ext.planned_action.confirmation_prompt or "").lower()

    same = run_agent_step(AgentRequest(goal="Click Local Help", page_map=pm, mode="act"), llm=_FakeLLM([]))
    assert same.status == "act"
    assert same.planned_action is not None
    assert same.planned_action.requires_confirmation is False


def test_p3_embedder_query_cache_avoids_repeated_encoding() -> None:
    embedder = SentenceTransformerEmbedder(model_name="fake-model", query_cache_size=4)
    encode_calls = 0

    class _FakeModel:
        def encode(self, texts: list[str], normalize_embeddings: bool = True, show_progress_bar: bool = False) -> list[list[float]]:
            nonlocal encode_calls
            encode_calls += 1
            return [[0.5, 0.5] for _ in texts]

    embedder._model = _FakeModel()
    v1 = embedder.embed(["same query"])
    v2 = embedder.embed(["same query"])
    assert v1 == v2
    assert encode_calls == 1
