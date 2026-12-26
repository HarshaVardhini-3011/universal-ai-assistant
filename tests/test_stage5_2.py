"""Stage 5.2 final polish regression tests: ellipsis-safe RAG snippets & leading-label disambiguation."""

from __future__ import annotations

from backend.app.planner import run_agent_step
from backend.app.retriever import _pick_best_snippet, tokenize
from backend.app.schemas import AgentRequest, PageMap


class ForbiddenLLM:
    def chat_json(self, messages: list[dict[str, str]], schema: dict[str, object]) -> dict[str, object]:
        raise AssertionError("LLM must not be invoked for deterministic/clarify planner decisions")


def test_rag_snippet_does_not_split_on_ellipsis_and_keeps_price() -> None:
    chunk = (
        "All products 1000 results. Warning! Demo website only. "
        "A Light in the ... £51.77 In stock Add to basket "
        "Tipping the Velvet £53.74 In stock Add to basket "
        "Soumission £50.10 In stock Add to basket"
    )
    snippet = _pick_best_snippet(
        chunk,
        set(tokenize("Find the book 'A Light in the Attic' and report its displayed price")),
    )
    assert "A Light in the" in snippet
    assert "£51.77" in snippet


def test_rag_snippet_centers_window_inside_long_catalog_sentence() -> None:
    prefix = "filler words " * 30
    chunk = f"{prefix}A Light in the ... £51.77 In stock Add to basket trailing text"
    snippet = _pick_best_snippet(
        chunk,
        set(tokenize("A Light in the Attic price")),
        max_chars=120,
    )
    assert "£51.77" in snippet


def test_leading_label_disambiguates_cart_without_guessing_duplicates() -> None:
    pm = PageMap.model_validate(
        {
            "url": "https://shop.example/inventory",
            "title": "Inventory",
            "captured_at": "2026-12-26T06:00:00Z",
            "headings": [],
            "elements": [
                {"id": "e1", "tag": "a", "role": "button", "name": "Cart, 1 item", "input_type": None, "sensitive": False, "bbox": {"x": 0, "y": 0, "width": 40, "height": 40}},
                {"id": "e2", "tag": "button", "role": "button", "name": "Add to cart", "input_type": None, "sensitive": False, "context": "Backpack", "price": "$29.99", "bbox": {"x": 10, "y": 100, "width": 120, "height": 34}},
                {"id": "e3", "tag": "button", "role": "button", "name": "Add to cart", "input_type": None, "sensitive": False, "context": "Bike Light", "price": "$9.99", "bbox": {"x": 10, "y": 200, "width": 120, "height": 34}},
            ],
            "truncated": False,
        }
    )

    # "Click Cart" uniquely matches leading label "Cart, 1 item" (e1), NOT "Add to cart".
    cart_res = run_agent_step(
        AgentRequest(goal="Click Cart", page_map=pm, mode="act"),
        llm=ForbiddenLLM(),
    )
    assert cart_res.status == "act"
    assert cart_res.planned_action is not None
    assert cart_res.planned_action.action.target_id == "e1"

    # "Click Add to cart" remains ambiguous -> authoritative clarify.
    add_res = run_agent_step(
        AgentRequest(goal="Click Add to cart", page_map=pm, mode="act"),
        llm=ForbiddenLLM(),
    )
    assert add_res.status == "clarify"
    assert add_res.planned_action is None

    # Two elements starting with "Cart" must STILL clarify (never guess!).
    pm_dup = PageMap.model_validate(
        {
            **pm.model_dump(),
            "elements": [
                *pm.model_dump()["elements"],
                {"id": "e4", "tag": "a", "role": "link", "name": "Cart summary", "input_type": None, "sensitive": False, "bbox": {"x": 0, "y": 50, "width": 80, "height": 20}},
            ],
        }
    )
    dup_res = run_agent_step(
        AgentRequest(goal="Click Cart", page_map=pm_dup, mode="act"),
        llm=ForbiddenLLM(),
    )
    assert dup_res.status == "clarify"
    assert dup_res.planned_action is None
