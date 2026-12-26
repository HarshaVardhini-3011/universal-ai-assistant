"""Unit & integration tests for Stage 4.1 corrective engineering fixes."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import httpx
import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from backend.app import main as main_module
from backend.app.jobs import AgentJobManager
from backend.app.ollama_client import (
    DEFAULT_OLLAMA_MAX_RETRIES,
    DEFAULT_OLLAMA_MODEL,
    DEFAULT_OLLAMA_TIMEOUT,
    OllamaClient,
    OllamaError,
)
from backend.app.planner import build_planner_messages, run_agent_step
from backend.app.router import route_intent
from backend.app.schemas import AgentRequest, AgentStepResponse, GuideStep, PageMap

client = TestClient(main_module.app)


class SequentialLLM:
    def __init__(self, responses: list[dict[str, Any] | Exception]) -> None:
        self._responses = list(responses)
        self.calls: list[list[dict[str, str]]] = []

    def chat_json(self, messages: list[dict[str, str]], schema: dict[str, Any]) -> dict[str, Any]:
        self.calls.append(messages)
        item = self._responses.pop(0)
        if isinstance(item, Exception):
            raise item
        return item


def sample_page_map() -> PageMap:
    return PageMap.model_validate(
        {
            "url": "https://example.org/account",
            "title": "Account",
            "captured_at": "2026-12-25T15:00:00Z",
            "headings": [{"level": 1, "text": "Account"}],
            "elements": [
                {
                    "id": "e1",
                    "tag": "input",
                    "role": "textbox",
                    "name": "Username",
                    "input_type": "text",
                    "sensitive": False,
                    "value": "standard_user",
                    "bbox": {"x": 10, "y": 10, "width": 200, "height": 30},
                },
                {
                    "id": "e2",
                    "tag": "input",
                    "role": "textbox",
                    "name": "Password",
                    "input_type": "password",
                    "sensitive": True,
                    "bbox": {"x": 10, "y": 50, "width": 200, "height": 30},
                },
                {
                    "id": "e3",
                    "tag": "input",
                    "role": "button",
                    "name": "Login",
                    "input_type": "submit",
                    "sensitive": False,
                    "bbox": {"x": 10, "y": 90, "width": 120, "height": 36},
                },
            ],
            "truncated": False,
        }
    )


def test_ollama_defaults_think_false_and_bounded_retries() -> None:
    assert DEFAULT_OLLAMA_MODEL == "qwen3.5:0.8b"
    assert DEFAULT_OLLAMA_TIMEOUT == 90.0
    assert DEFAULT_OLLAMA_MAX_RETRIES == 2

    attempts = 0
    sleeps: list[float] = []

    def transient_then_ok(request: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        body = json.loads(request.content.decode("utf-8"))
        assert body["think"] is False
        if attempts == 1:
            return httpx.Response(503, text="busy")
        return httpx.Response(200, json={"message": {"content": '{"decision":"clarify","reason":"ok"}'}})

    oc = OllamaClient(
        max_retries=2,
        transport=httpx.MockTransport(transient_then_ok),
        sleep_fn=sleeps.append,
    )
    out = oc.chat_json([{"role": "user", "content": "hi"}], {"type": "object"})
    assert out["decision"] == "clarify"
    assert attempts == 2
    assert sleeps == [0.5]

    # Deterministic 404 (model not found) must NOT retry.
    calls_404 = 0

    def fail_404(request: httpx.Request) -> httpx.Response:
        nonlocal calls_404
        calls_404 += 1
        return httpx.Response(404, text='{"error":"model missing"}')

    oc_404 = OllamaClient(max_retries=2, transport=httpx.MockTransport(fail_404), sleep_fn=sleeps.append)
    with pytest.raises(OllamaError, match="HTTP 404"):
        oc_404.chat_json([{"role": "user", "content": "hi"}], {"type": "object"})
    assert calls_404 == 1


def test_guide_mode_is_distinct_and_never_returns_executable_action() -> None:
    assert route_intent("Guide me to the Login button").intent == "guide"
    assert route_intent("Show me how to sign in").intent == "guide"
    assert route_intent("Walk me through updating my account").intent == "guide"

    pm = sample_page_map()
    llm = SequentialLLM(
        [
            {
                "steps": [
                    {"step_number": 1, "target_id": "e1", "instruction": "Enter your username in e1."},
                    {"step_number": 2, "target_id": "e99", "instruction": "Hallucinated target stripped."},
                ],
                "summary": "Login guide",
            }
        ]
    )
    res = run_agent_step(
        AgentRequest(goal="Guide me to log in", page_map=pm, mode="guide"),
        llm=llm,
    )
    assert res.intent == "guide"
    assert res.status == "guide"
    assert res.planned_action is None
    assert len(res.guide_steps) == 2
    assert res.guide_steps[0].target_id == "e1"
    assert res.guide_steps[1].target_id is None  # hallucinated ID stripped safely

    # Fallback when LLM is unavailable still produces safe deterministic Guide steps.
    fallback = run_agent_step(
        AgentRequest(goal="Guide me to the Login button", page_map=pm, mode="guide"),
        llm=None,
    )
    assert fallback.status == "guide"
    assert fallback.planned_action is None
    assert any(s.target_id == "e3" for s in fallback.guide_steps)

    # Schema invariant forbids planned_action when status='guide'.
    with pytest.raises(ValidationError, match="NEVER include planned_action"):
        AgentStepResponse.model_validate(
            {
                "intent": "guide",
                "status": "guide",
                "step": 1,
                "max_steps": 8,
                "guide_steps": [{"step_number": 1, "instruction": "Click e3."}],
                "planned_action": {
                    "action": {"action": "click", "target_id": "e3"},
                    "reason": "illegal",
                    "requires_confirmation": False,
                },
            }
        )


def test_planner_retries_malformed_decision_up_to_max_retries() -> None:
    pm = sample_page_map()
    llm = SequentialLLM(
        [
            {"decision": "act", "reason": "Missing action first time"},
            {"decision": "act", "action": {"action": "click", "target_id": "e1"}, "reason": "Focus username"},
        ]
    )
    res = run_agent_step(
        AgentRequest(goal="Click username", page_map=pm, mode="act", max_retries=1),
        llm=llm,
        use_deterministic=False,
    )
    assert res.status == "act"
    assert len(llm.calls) == 2
    assert res.planned_action is not None

    # Exhausting max_retries fails closed with status='stop'.
    bad_llm = SequentialLLM(
        [
            {"decision": "act", "reason": "Missing action"},
            {"decision": "act", "reason": "Still missing"},
        ]
    )
    stopped = run_agent_step(
        AgentRequest(goal="Click username", page_map=pm, mode="act", max_retries=1),
        llm=bad_llm,
        use_deterministic=False,
    )
    assert stopped.status == "stop"
    assert len(bad_llm.calls) == 2


def test_hybrid_task_abstains_instead_of_returning_uncited_llm_answer() -> None:
    pm = sample_page_map()
    llm = SequentialLLM(
        [
            {
                "decision": "answer",
                "reason": "Guessed answer with no qualifying chunks",
                "answer": "Ungrounded guess £99.99",
            }
        ]
    )
    res = run_agent_step(
        AgentRequest(goal="Find the price and open it", page_map=pm),
        llm=llm,
    )
    assert res.status == "answer"
    assert res.final_answer is not None
    assert res.final_answer.abstained is True
    assert res.final_answer.citations == []
    assert "£99.99" not in res.final_answer.answer


def test_prompt_never_contains_field_values_from_page_map() -> None:
    pm = sample_page_map()
    messages = build_planner_messages(AgentRequest(goal="Click Login", page_map=pm), [])
    combined = "\n".join(m["content"] for m in messages)
    assert "standard_user" not in combined  # values stripped even for non-sensitive fields in LLM prompt


def test_async_agent_job_lifecycle_and_endpoints(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    mgr = AgentJobManager()
    temp_http_mgr = AgentJobManager(db_path=tmp_path / "stage4_1_jobs.sqlite")
    monkeypatch.setattr(main_module, "default_job_manager", temp_http_mgr)

    def slow_ok() -> AgentStepResponse:
        time.sleep(0.05)
        return AgentStepResponse(
            intent="guide",
            status="guide",
            step=1,
            max_steps=8,
            guide_steps=[GuideStep(step_number=1, target_id="e3", instruction="Click Login (e3).")],
        )

    jid = mgr.submit(slow_ok)
    deadline = time.time() + 2.0
    final_status = None
    while time.time() < deadline:
        st = mgr.get(jid)
        if st is not None and st.status in {"completed", "failed"}:
            final_status = st
            break
        time.sleep(0.02)
    assert final_status is not None
    assert final_status.status == "completed"
    assert final_status.result is not None
    assert final_status.result.status == "guide"

    # Test HTTP POST /agent/step/async and GET /agent/jobs/{job_id}.
    monkeypatch.setattr(
        main_module,
        "run_agent_step",
        lambda req: AgentStepResponse(
            intent="clarify",
            status="clarify",
            step=req.step,
            max_steps=req.max_steps,
            clarification_question="Which element?",
        ),
    )
    created = client.post(
        "/agent/step/async",
        json={"goal": "click it", "page_map": sample_page_map().model_dump()},
    )
    assert created.status_code == 202
    job_id = created.json()["job_id"]

    polled = None
    deadline = time.time() + 2.0
    while time.time() < deadline:
        r = client.get(f"/agent/jobs/{job_id}")
        assert r.status_code == 200
        if r.json()["status"] == "completed":
            polled = r.json()
            break
        time.sleep(0.02)
    assert polled is not None
    assert polled["result"]["status"] == "clarify"

    assert client.get("/agent/jobs/does-not-exist").status_code == 404
    temp_http_mgr.close()
