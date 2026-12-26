"""Stage 6.1 regression tests: ambiguous search detection (B-01) and semantic topic grounding (B-05)."""

from __future__ import annotations

from typing import Any

from backend.app.planner import run_agent_step
from backend.app.schemas import AgentRequest, PageMap


class ForbiddenLLM:
    def chat_json(self, messages: list[dict[str, str]], schema: dict[str, Any]) -> dict[str, Any]:
        raise AssertionError("LLM must NOT be invoked for authoritative search/topic clarification!")


def _docs_pm(search_count: int = 2) -> PageMap:
    elements: list[dict[str, Any]] = []
    for i in range(search_count):
        elements.append(
            {
                "id": f"e{len(elements) + 1}",
                "tag": "input",
                "role": "searchbox",
                "name": "Quick search",
                "input_type": "search",
                "sensitive": False,
                "bbox": {"x": 10, "y": 10 + i * 40, "width": 150, "height": 24},
            }
        )
    # Add realistic docs links (note repeated 'Python' + distinctive 'Library').
    for label in [
        "What's new in Python 3.15?",
        "Tutorial",
        "Library reference",
        "Language reference",
        "Installing Python modules",
        "Python's C API",
        "Asyncio documentation",
    ]:
        elements.append(
            {
                "id": f"e{len(elements) + 1}",
                "tag": "a",
                "role": "link",
                "name": label,
                "input_type": None,
                "sensitive": False,
                "bbox": {"x": 10, "y": 100 + len(elements) * 24, "width": 200, "height": 20},
            }
        )
    return PageMap.model_validate(
        {
            "url": "https://docs.python.org/3/",
            "title": "Python 3.15.3 documentation",
            "captured_at": "2026-12-26T15:30:00Z",
            "headings": [{"level": 1, "text": "Python 3.15.3 documentation"}],
            "elements": elements,
            "truncated": False,
        }
    )


def test_multiple_search_fields_clarifies_without_calling_llm() -> None:
    res = run_agent_step(
        AgentRequest(goal='Search for "asyncio"', page_map=_docs_pm(search_count=2), mode="act"),
        llm=ForbiddenLLM(),
    )
    assert res.status == "clarify"
    assert res.planned_action is None
    assert "e1" in (res.clarification_question or "") and "e2" in (res.clarification_question or "")


def test_single_search_field_types_deterministically() -> None:
    res = run_agent_step(
        AgentRequest(goal='Search for "asyncio"', page_map=_docs_pm(search_count=1), mode="act"),
        llm=ForbiddenLLM(),
    )
    assert res.status == "act"
    assert res.planned_action is not None
    assert res.planned_action.action.action == "type"
    assert res.planned_action.action.target_id == "e1"
    assert res.planned_action.action.text == "asyncio"


def test_missing_search_field_clarifies_without_calling_llm() -> None:
    res = run_agent_step(
        AgentRequest(goal='Search for "asyncio"', page_map=_docs_pm(search_count=0), mode="act"),
        llm=ForbiddenLLM(),
    )
    assert res.status == "clarify"
    assert res.planned_action is None
    assert "could not find a search input" in (res.clarification_question or "").lower()


def test_semantic_topic_grounding_and_missing_topic_safety() -> None:
    pm = _docs_pm(search_count=1)

    # B-05: "Find help about Python libraries" matches 'Library reference' (rare-token weighting)
    # without crashing into status='stop' on qwen3.5:0.8b.
    res_lib = run_agent_step(
        AgentRequest(goal="Find help about Python libraries", page_map=pm, mode="act"),
        llm=ForbiddenLLM(),
    )
    assert res_lib.status in {"act", "clarify"}
    if res_lib.status == "act":
        assert res_lib.planned_action is not None
        assert res_lib.planned_action.action.target_id == "e4"  # 'Library reference'
    else:
        assert "Library reference" in (res_lib.clarification_question or "")

    # Unique single-token semantic match.
    res_async = run_agent_step(
        AgentRequest(goal="Find docs for asyncio", page_map=pm, mode="act"),
        llm=ForbiddenLLM(),
    )
    assert res_async.status == "act"
    assert res_async.planned_action is not None
    assert res_async.planned_action.action.target_id == "e8"  # 'Asyncio documentation'

    # Non-existent semantic topic safely clarifies without inventing an action.
    res_none = run_agent_step(
        AgentRequest(goal="Find help about quantum teleportation", page_map=pm, mode="act"),
        llm=ForbiddenLLM(),
    )
    assert res_none.status == "clarify"
    assert res_none.planned_action is None


def test_guide_mode_non_execution_preserved_on_docs_page() -> None:
    res = run_agent_step(
        AgentRequest(goal="Guide me to search", page_map=_docs_pm(search_count=2), mode="guide"),
        llm=None,
    )
    assert res.status == "guide"
    assert res.planned_action is None
    assert any(s.target_id in {"e1", "e2"} for s in res.guide_steps)
