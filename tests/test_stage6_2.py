"""Stage 6.2 regression tests: multi-step task understanding, bounded context retention,
follow-up reference resolution, cross-origin isolation, stale-ref safety, and Guide/confirm guards.
"""

from __future__ import annotations

from typing import Any

from backend.app.context import sanitize_context_for_page
from backend.app.planner import run_agent_step
from backend.app.schemas import (
    AgentRequest,
    ConversationContext,
    FocusedEntity,
    PageMap,
    VisitedPageRef,
)


class ForbiddenLLM:
    def chat_json(self, messages: list[dict[str, str]], schema: dict[str, Any]) -> dict[str, Any]:
        raise AssertionError("LLM must NOT be invoked for deterministic context/follow-up resolution!")


def _shop_pm(url: str = "https://shop.example/inventory", items: list[tuple[str, str]] | None = None) -> PageMap:
    if items is None:
        items = [
            ("Sauce Labs Backpack", "$29.99"),
            ("Sauce Labs Bike Light", "$9.99"),
        ]
    elements = [
        {
            "id": f"e{i + 1}",
            "tag": "button",
            "role": "button",
            "name": "Add to cart",
            "input_type": None,
            "sensitive": False,
            "context": name,
            "price": price,
            "bbox": {"x": 10, "y": 10 + i * 80, "width": 120, "height": 34},
        }
        for i, (name, price) in enumerate(items)
    ]
    elements.append(
        {
            "id": f"e{len(elements) + 1}",
            "tag": "input",
            "role": "textbox",
            "name": "Password",
            "input_type": "password",
            "sensitive": True,
            "bbox": {"x": 10, "y": 400, "width": 120, "height": 30},
        }
    )
    return PageMap.model_validate(
        {
            "url": url,
            "title": "Shop Inventory",
            "captured_at": "2026-12-26T16:00:00Z",
            "headings": [{"level": 1, "text": "Products"}],
            "elements": elements,
            "truncated": False,
        }
    )


def _docs_pm(url: str = "https://docs.example/python/", extra_link: str = "Library reference") -> PageMap:
    elements = [
        {
            "id": "e1",
            "tag": "a",
            "role": "link",
            "name": extra_link,
            "input_type": None,
            "sensitive": False,
            "bbox": {"x": 10, "y": 10, "width": 150, "height": 22},
        },
        {
            "id": "e2",
            "tag": "a",
            "role": "link",
            "name": "Tutorial",
            "input_type": None,
            "sensitive": False,
            "bbox": {"x": 10, "y": 40, "width": 120, "height": 22},
        },
    ]
    return PageMap.model_validate(
        {
            "url": url,
            "title": "Docs Home",
            "captured_at": "2026-12-26T16:00:00Z",
            "headings": [{"level": 1, "text": "Documentation"}, {"level": 2, "text": "Examples"}],
            "elements": elements,
            "truncated": False,
        }
    )


def test_multistep_product_context_and_price_followup() -> None:
    pm = _shop_pm()
    # Turn 1: Add Sauce Labs Backpack to cart -> records last_entity with price $29.99.
    r1 = run_agent_step(
        AgentRequest(goal="Add the Sauce Labs Backpack to the cart", page_map=pm, mode="act"),
        llm=ForbiddenLLM(),
    )
    assert r1.status == "act"
    assert r1.updated_context is not None
    assert r1.updated_context.last_entity is not None
    assert r1.updated_context.last_entity.name == "Sauce Labs Backpack"
    assert r1.updated_context.last_entity.price == "$29.99"

    # Turn 2: Follow-up "What is its price?" resolves strictly from live PageMap + context.
    r2 = run_agent_step(
        AgentRequest(goal="What is its price?", page_map=pm, context=r1.updated_context),
        llm=ForbiddenLLM(),
    )
    assert r2.status == "answer"
    assert r2.final_answer is not None
    assert "$29.99" in r2.final_answer.answer
    assert "Sauce Labs Backpack" in r2.final_answer.answer

    # Turn 3: "Find more information about it."
    r3 = run_agent_step(
        AgentRequest(goal="Find more information about it", page_map=pm, context=r2.updated_context),
        llm=ForbiddenLLM(),
    )
    assert r3.status == "answer"
    assert r3.final_answer is not None
    assert "$29.99" in r3.final_answer.answer

    # Turn 4: "Explain this." summarizes live page structure without hallucinating.
    r4 = run_agent_step(
        AgentRequest(goal="Explain this", page_map=pm, context=r3.updated_context),
        llm=ForbiddenLLM(),
    )
    assert r4.status == "answer"
    assert r4.final_answer is not None
    assert "Shop Inventory" in r4.final_answer.answer
    assert "1 sensitive field(s) protected" in r4.final_answer.answer


def test_followup_open_revalidates_live_ids_and_handles_disappeared_element() -> None:
    pm1 = _docs_pm("https://docs.example/home", extra_link="Library reference")
    r1 = run_agent_step(
        AgentRequest(goal="Click Library reference", page_map=pm1, mode="act"),
        llm=ForbiddenLLM(),
    )
    assert r1.updated_context is not None
    ctx = r1.updated_context

    # Same link now has a DIFFERENT id (e9) on a refreshed/re-ordered page -> MUST pick e9, NEVER stale e1!
    pm_reordered = PageMap.model_validate(
        {
            "url": "https://docs.example/home",
            "title": "Docs Home",
            "captured_at": "2026-12-26T16:01:00Z",
            "headings": [],
            "elements": [
                {"id": "e9", "tag": "a", "role": "link", "name": "Library reference", "input_type": None, "sensitive": False, "bbox": {"x": 0, "y": 0, "width": 120, "height": 20}},
            ],
            "truncated": False,
        }
    )
    r_open = run_agent_step(
        AgentRequest(goal="Open that page", page_map=pm_reordered, context=ctx),
        llm=ForbiddenLLM(),
    )
    assert r_open.status == "act"
    assert r_open.planned_action is not None
    assert r_open.planned_action.action.target_id == "e9"

    # Element disappeared after navigation -> MUST clarify safely, NEVER reuse stale e1!
    pm_gone = _docs_pm("https://docs.example/other", extra_link="Release notes")
    r_gone = run_agent_step(
        AgentRequest(goal="Open that page", page_map=pm_gone, context=ctx),
        llm=ForbiddenLLM(),
    )
    assert r_gone.status == "clarify"
    assert r_gone.planned_action is None
    assert "no longer visible" in (r_gone.clarification_question or "").lower()


def test_go_back_to_previous_result_and_cross_origin_isolation() -> None:
    pm1 = _docs_pm("https://docs.example/start")
    r1 = run_agent_step(AgentRequest(goal="Click Library reference", page_map=pm1, mode="act"), llm=ForbiddenLLM())
    pm2 = _docs_pm("https://docs.example/library", extra_link="List methods")
    r2 = run_agent_step(AgentRequest(goal="Explain this", page_map=pm2, context=r1.updated_context), llm=ForbiddenLLM())
    assert r2.updated_context is not None
    assert len(r2.updated_context.visited_pages) == 2

    # Same-origin back works cleanly.
    r_back = run_agent_step(
        AgentRequest(goal="Go back to the previous result", page_map=pm2, context=r2.updated_context),
        llm=ForbiddenLLM(),
    )
    assert r_back.status == "act"
    assert r_back.planned_action is not None
    assert r_back.planned_action.action.action == "navigate"
    assert r_back.planned_action.action.target == "back"

    # Switching to an UNRELATED origin MUST wipe prior entity, price, visited_pages, and steps!
    shop_pm = _shop_pm("https://other-site.example/catalog")
    isolated = sanitize_context_for_page(r2.updated_context, shop_pm)
    assert isolated.session_origin == "https://other-site.example"
    assert isolated.last_entity is None
    assert isolated.completed_steps == []
    assert [p.url for p in isolated.visited_pages] == ["https://other-site.example/catalog"]

    # Asking "What is its price?" after switching origins MUST clarify instead of leaking prior site!
    r_leak = run_agent_step(
        AgentRequest(goal="What is its price?", page_map=shop_pm, context=r2.updated_context),
        llm=ForbiddenLLM(),
    )
    assert r_leak.status == "clarify"


def test_continue_from_paused_or_clarified_session_never_auto_replays() -> None:
    pm = _shop_pm()
    ctx = ConversationContext(
        session_origin="https://shop.example",
        pending_clarification="Which product should I add?",
        last_interrupted_step="Blocked action 'type' on sensitive field e3",
        visited_pages=[VisitedPageRef(url=pm.url, title=pm.title, origin="https://shop.example")],
        last_entity=FocusedEntity(name="Sauce Labs Backpack", role="button", price="$29.99", source_url=pm.url),
    )
    res = run_agent_step(
        AgentRequest(goal="Continue from where we stopped", page_map=pm, context=ctx),
        llm=ForbiddenLLM(),
    )
    assert res.status == "clarify"
    assert res.planned_action is None
    assert "Which product should I add?" in (res.clarification_question or "")

    # Without pending_clarification, surfaces last_interrupted_step safely without auto-replaying.
    ctx2 = ctx.model_copy(update={"pending_clarification": None})
    res2 = run_agent_step(
        AgentRequest(goal="Continue from where we stopped", page_map=pm, context=ctx2),
        llm=ForbiddenLLM(),
    )
    assert res2.status == "clarify"
    assert res2.planned_action is None
    assert "not auto-replayed" in (res2.clarification_question or "").lower()


def test_sensitive_actions_and_guide_mode_never_leak_or_execute_with_context() -> None:
    pm = _shop_pm()
    r_pw = run_agent_step(
        AgentRequest(goal='Type "DummySecret!62" into Password', page_map=pm, mode="act"),
        llm=ForbiddenLLM(),
    )
    assert r_pw.status == "stop"
    assert r_pw.updated_context is not None
    serialized = r_pw.updated_context.model_dump_json()
    assert "DummySecret!62" not in serialized
    assert r_pw.updated_context.last_entity is None

    # Guide mode ignores follow-up auto-execution and stays strictly non-executing.
    ctx_with_entity = ConversationContext(
        session_origin="https://shop.example",
        last_entity=FocusedEntity(name="Sauce Labs Backpack", role="button", price="$29.99", source_url=pm.url),
    )
    r_guide = run_agent_step(
        AgentRequest(goal="Open that page", page_map=pm, mode="guide", context=ctx_with_entity),
        llm=None,
    )
    assert r_guide.status == "guide"
    assert r_guide.planned_action is None


def test_more_info_prefers_priced_focused_entity_and_clarifies_multi_entity_ambiguity() -> None:
    # Simulates SauceDemo inventory where e4 is a title-only link and e6 is the priced Add-to-cart button.
    pm = PageMap.model_validate(
        {
            "url": "https://shop.example/inventory",
            "title": "Products",
            "captured_at": "2026-12-26T16:10:00Z",
            "headings": [],
            "elements": [
                {"id": "e4", "tag": "a", "role": "button", "name": "View details for Sauce Labs Backpack", "input_type": None, "sensitive": False, "bbox": {"x": 10, "y": 10, "width": 160, "height": 24}},
                {"id": "e6", "tag": "button", "role": "button", "name": "Add to cart", "input_type": None, "sensitive": False, "context": "View details for Sauce Labs Backpack", "price": "$29.99", "bbox": {"x": 10, "y": 50, "width": 120, "height": 34}},
            ],
            "truncated": False,
        }
    )
    ctx = ConversationContext(
        session_origin="https://shop.example",
        last_entity=FocusedEntity(
            name="View details for Sauce Labs Backpack",
            role="button",
            price="$29.99",
            source_url=pm.url,
        ),
    )
    r_info = run_agent_step(
        AgentRequest(goal="Find more information about it", page_map=pm, context=ctx),
        llm=ForbiddenLLM(),
    )
    assert r_info.status == "answer"
    assert r_info.final_answer is not None
    assert "id=e6" in r_info.final_answer.answer
    assert "$29.99" in r_info.final_answer.answer

    # Multiple genuinely distinct entities matching partial entity name -> clarify (never guess!).
    pm_amb = PageMap.model_validate(
        {
            "url": "https://shop.example/search",
            "title": "Search",
            "captured_at": "2026-12-26T16:10:00Z",
            "headings": [],
            "elements": [
                {"id": "e1", "tag": "button", "role": "button", "name": "Add to cart", "input_type": None, "sensitive": False, "context": "Sauce Labs T-Shirt Red", "price": "$15.99", "bbox": {"x": 10, "y": 10, "width": 120, "height": 34}},
                {"id": "e2", "tag": "button", "role": "button", "name": "Add to cart", "input_type": None, "sensitive": False, "context": "Sauce Labs T-Shirt Black", "price": "$17.99", "bbox": {"x": 10, "y": 60, "width": 120, "height": 34}},
            ],
            "truncated": False,
        }
    )
    ctx_amb = ConversationContext(
        session_origin="https://shop.example",
        last_entity=FocusedEntity(name="Sauce Labs T-Shirt", role="button", source_url=pm_amb.url),
    )
    r_amb = run_agent_step(
        AgentRequest(goal="Find more information about it", page_map=pm_amb, context=ctx_amb),
        llm=ForbiddenLLM(),
    )
    assert r_amb.status == "clarify"
    assert r_amb.planned_action is None
