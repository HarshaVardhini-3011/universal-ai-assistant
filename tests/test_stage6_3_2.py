"""Stage 6.3.2 regression tests: Guide Mode ranking precision, detail-page static prices, and compound prompt fast-path."""

from __future__ import annotations

from typing import Any

from backend.app.planner import _light_stem, run_agent_step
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


def _bbox(x: float = 0, y: float = 0, w: float = 100, h: float = 30) -> BoundingBox:
    return BoundingBox(x=x, y=y, width=w, height=h)


def test_guide_mode_stemming_preserves_distinct_words_and_ranks_new_first() -> None:
    """S63-07 regression: 'newest stories' ranks 'new' #1 ahead of 'Hacker News' and unnamed logo."""
    assert _light_stem("news") == "news"
    assert _light_stem("status") == "status"
    assert _light_stem("newest") == "new"
    assert _light_stem("stories") == "story"

    pm = PageMap(
        url="https://forum.example/",
        title="Forum",
        captured_at="2026-12-26T00:00:00Z",
        elements=[
            InteractiveElement(id="e1", tag="a", role="link", name="", context="Top navigation", bbox=_bbox()),
            InteractiveElement(id="e2", tag="a", role="link", name="Hacker News", bbox=_bbox()),
            InteractiveElement(id="e3", tag="a", role="link", name="new", bbox=_bbox()),
            InteractiveElement(id="e4", tag="a", role="link", name="past", bbox=_bbox()),
            InteractiveElement(id="e5", tag="a", role="link", name="comments", bbox=_bbox()),
        ],
    )
    res = run_agent_step(AgentRequest(goal="How do I view the newest stories?", page_map=pm, mode="guide"))
    assert res.status == "guide"
    assert res.planned_action is None
    assert res.guide_steps is not None
    assert res.guide_steps[0].target_id == "e3"


def test_detail_page_price_answers_named_and_explain_queries_without_rag() -> None:
    """S63-04 regression: detail-page page_subject/page_price answers directly with confidence=1.0."""
    pm = PageMap(
        url="https://catalog.example/item/alpha",
        title="Alpha Item | Catalog",
        captured_at="2026-12-26T00:00:00Z",
        headings=[Heading(level=1, text="Alpha Item")],
        elements=[InteractiveElement(id="e1", tag="button", role="button", name="Add to basket", bbox=_bbox())],
        page_subject="Alpha Item",
        page_price="£51.77",
    )
    llm = _FakeLLM([])
    price_res = run_agent_step(
        AgentRequest(goal="What is the price of Alpha Item?", page_map=pm),
        llm=llm,
    )
    assert llm.calls == 0
    assert price_res.status == "answer"
    assert price_res.final_answer is not None
    assert price_res.final_answer.abstained is False
    assert price_res.final_answer.confidence == 1.0
    assert "£51.77" in price_res.final_answer.answer
    assert "catalog.example/item/alpha" in price_res.final_answer.answer

    explain_res = run_agent_step(AgentRequest(goal="Explain this", page_map=pm), llm=llm)
    assert explain_res.final_answer is not None
    assert "£51.77" in explain_res.final_answer.answer


def test_compound_prompt_fast_path_acts_on_unique_and_clarifies_ambiguous() -> None:
    """S63-05 regression: compound request executes step 1 cleanly or clarifies without LLM wait."""
    pm_unique = PageMap(
        url="https://catalog.example/",
        title="Catalog",
        captured_at="2026-12-26T00:00:00Z",
        elements=[
            InteractiveElement(id="e1", tag="a", role="link", name="Alpha Item", bbox=_bbox()),
            InteractiveElement(id="e2", tag="a", role="link", name="Beta Item", bbox=_bbox()),
        ],
    )
    llm = _FakeLLM([])
    res = run_agent_step(
        AgentRequest(
            goal="Find the book Alpha Item, open it, and tell me its price.",
            page_map=pm_unique,
            mode="act",
        ),
        llm=llm,
    )
    assert llm.calls == 0
    assert res.status == "act"
    assert res.planned_action is not None
    assert res.planned_action.action.action == "click"
    assert res.planned_action.action.target_id == "e1"

    pm_ambig = PageMap(
        url="https://catalog.example/",
        title="Catalog",
        captured_at="2026-12-26T00:00:00Z",
        elements=[
            InteractiveElement(id="e1", tag="a", role="link", name="Alpha Edition One", bbox=_bbox()),
            InteractiveElement(id="e2", tag="a", role="link", name="Alpha Edition Two", bbox=_bbox()),
        ],
    )
    res_ambig = run_agent_step(
        AgentRequest(
            goal="Find the book Alpha, open it, and tell me its price.",
            page_map=pm_ambig,
            mode="act",
        ),
        llm=llm,
    )
    assert llm.calls == 0
    assert res_ambig.status == "clarify"
    assert "e1" in (res_ambig.clarification_question or "")
    assert "e2" in (res_ambig.clarification_question or "")


def test_compound_prompt_respects_external_link_confirmation_gate() -> None:
    pm = PageMap(
        url="https://example.org/",
        title="Home",
        captured_at="2026-12-26T00:00:00Z",
        elements=[
            InteractiveElement(id="e1", tag="a", role="link", name="Partner Guide", is_external=True, bbox=_bbox()),
        ],
    )
    res = run_agent_step(
        AgentRequest(goal="Find the page Partner Guide, open it, and tell me its details.", page_map=pm, mode="act"),
        llm=_FakeLLM([]),
    )
    assert res.status == "confirm"
    assert res.planned_action is not None
    assert res.planned_action.requires_confirmation is True
