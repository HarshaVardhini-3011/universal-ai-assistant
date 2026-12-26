"""Stage 4.3 tests: deterministic planner, flat Ollama schema, idempotency, and SQLite persistence."""

from __future__ import annotations

import concurrent.futures
import threading
import time
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from backend.app import main as main_module
from backend.app.jobs import AgentJobManager, validate_idempotency_key
from backend.app.planner import FlatPlannerDecision, run_agent_step, try_deterministic_plan
from backend.app.schemas import (
    ActionHistoryItem,
    AgentRequest,
    AgentStepResponse,
    GuideStep,
    PageMap,
)


class StubLLM:
    def __init__(self, responses: list[dict[str, Any]]) -> None:
        self._responses = list(responses)
        self.calls: list[dict[str, Any]] = []

    def chat_json(self, messages: list[dict[str, str]], schema: dict[str, Any]) -> dict[str, Any]:
        self.calls.append({"messages": messages, "schema": schema})
        return self._responses.pop(0)


def sample_page_map() -> PageMap:
    return PageMap.model_validate(
        {
            "url": "https://shop.example/catalog",
            "title": "Catalog",
            "captured_at": "2026-12-25T16:00:00Z",
            "headings": [{"level": 1, "text": "Catalog"}],
            "elements": [
                {
                    "id": "e1",
                    "tag": "input",
                    "role": "textbox",
                    "name": "Search products",
                    "input_type": "search",
                    "sensitive": False,
                    "bbox": {"x": 10, "y": 10, "width": 200, "height": 32},
                },
                {
                    "id": "e2",
                    "tag": "input",
                    "role": "textbox",
                    "name": "Password",
                    "input_type": "password",
                    "sensitive": True,
                    "bbox": {"x": 10, "y": 50, "width": 200, "height": 32},
                },
                {
                    "id": "e3",
                    "tag": "select",
                    "role": "combobox",
                    "name": "Sort order",
                    "input_type": None,
                    "sensitive": False,
                    "bbox": {"x": 10, "y": 90, "width": 160, "height": 32},
                },
                {
                    "id": "e4",
                    "tag": "a",
                    "role": "link",
                    "name": "Learn more",
                    "input_type": None,
                    "sensitive": False,
                    "bbox": {"x": 10, "y": 130, "width": 120, "height": 28},
                },
                {
                    "id": "e5",
                    "tag": "button",
                    "role": "button",
                    "name": "Add to cart",
                    "input_type": None,
                    "sensitive": False,
                    "bbox": {"x": 10, "y": 170, "width": 120, "height": 32},
                },
                {
                    "id": "e6",
                    "tag": "button",
                    "role": "button",
                    "name": "Add to cart",
                    "input_type": None,
                    "sensitive": False,
                    "bbox": {"x": 150, "y": 170, "width": 120, "height": 32},
                },
                {
                    "id": "e7",
                    "tag": "input",
                    "role": "button",
                    "name": "Delete account",
                    "input_type": "submit",
                    "sensitive": False,
                    "bbox": {"x": 10, "y": 220, "width": 140, "height": 32},
                },
            ],
            "truncated": False,
        }
    )


def test_deterministic_planner_handles_unambiguous_single_step_actions() -> None:
    pm = sample_page_map()

    # Scroll viewport
    d = try_deterministic_plan(AgentRequest(goal="Scroll down", page_map=pm, mode="act"))
    assert d is not None and d.action is not None
    assert d.action.action == "scroll" and d.action.direction == "down"

    # Scroll to unique element
    d = try_deterministic_plan(AgentRequest(goal="Scroll to Sort order", page_map=pm, mode="act"))
    assert d is not None and d.action is not None
    assert d.action.action == "scroll" and d.action.target_id == "e3"

    # History navigation
    d = try_deterministic_plan(AgentRequest(goal="Go back", page_map=pm, mode="act"))
    assert d is not None and d.action is not None
    assert d.action.action == "navigate" and d.action.target == "back"

    # Cross-origin navigation sets allow_cross_origin=True so confirmation gate triggers.
    d_nav = run_agent_step(
        AgentRequest(goal="Navigate to https://other.example/page", page_map=pm, mode="act"),
        llm=StubLLM([]),
    )
    assert d_nav.status == "confirm"
    assert d_nav.planned_action is not None

    # Highlight by direct ID
    d = try_deterministic_plan(AgentRequest(goal="Highlight e4", page_map=pm, mode="act"))
    assert d is not None and d.action is not None
    assert d.action.action == "highlight" and d.action.target_id == "e4"

    # Click unique link
    res = run_agent_step(
        AgentRequest(goal="Click Learn more link", page_map=pm, mode="act"),
        llm=StubLLM([]),
    )
    assert res.status == "act"
    assert res.planned_action is not None
    assert res.planned_action.action.action == "click"
    assert res.planned_action.action.target_id == "e4"

    # Type quoted text into unique field
    res = run_agent_step(
        AgentRequest(goal='Type "wireless mouse" into Search products', page_map=pm, mode="act"),
        llm=StubLLM([]),
    )
    assert res.status == "act"
    assert res.planned_action is not None
    assert res.planned_action.action.action == "type"
    assert res.planned_action.action.target_id == "e1"
    assert res.planned_action.action.text == "wireless mouse"
    assert "wireless mouse" not in res.planned_action.reason

    # Select dropdown option
    res = run_agent_step(
        AgentRequest(goal="Select Price high to low from Sort order", page_map=pm, mode="act"),
        llm=StubLLM([]),
    )
    assert res.status == "act"
    assert res.planned_action is not None
    assert res.planned_action.action.action == "select"
    assert res.planned_action.action.target_id == "e3"


def test_deterministic_planner_preserves_safety_and_defers_ambiguity() -> None:
    pm = sample_page_map()

    # Duplicate element label ("Add to cart" on e5 & e6) must return authoritative clarify (Stage 5.1 Fix A).
    dup_res = try_deterministic_plan(AgentRequest(goal="Click Add to cart", page_map=pm, mode="act"))
    assert dup_res is not None and dup_res.decision == "clarify"
    assert "e5" in (dup_res.clarification_question or "") and "e6" in (dup_res.clarification_question or "")

    # Multi-step "then" goal must return None -> defer to LLM.
    assert (
        try_deterministic_plan(
            AgentRequest(goal="Scroll down and then click Learn more", page_map=pm, mode="act")
        )
        is None
    )

    # Sensitive password field is hard-blocked BEFORE touching LLM and never echoes secret text.
    secret = "DummyPass!987"
    res_pw = run_agent_step(
        AgentRequest(goal=f'Type "{secret}" into Password', page_map=pm, mode="act"),
        llm=StubLLM([]),
    )
    assert res_pw.status == "stop"
    assert "sensitive" in (res_pw.error or "").lower()
    assert secret not in (res_pw.error or "")

    # Destructive submit button still requires confirmation gate.
    res_del = run_agent_step(
        AgentRequest(goal="Click Delete account", page_map=pm, mode="act"),
        llm=StubLLM([]),
    )
    assert res_del.status == "confirm"
    assert res_del.planned_action is not None
    assert res_del.planned_action.requires_confirmation is True

    # Already-executed identical step in history is not blindly repeated.
    d_repeat = try_deterministic_plan(
        AgentRequest(
            goal="Scroll down",
            page_map=pm,
            mode="act",
            history=[
                ActionHistoryItem(
                    step=1,
                    action={"action": "scroll", "direction": "down"},
                    ok=True,
                )
            ],
        )
    )
    assert d_repeat is None


def test_flat_ollama_schema_is_union_free_and_strictly_validated() -> None:
    schema = FlatPlannerDecision.model_json_schema()
    assert "$defs" not in schema
    assert schema.get("additionalProperties") is False

    pm = sample_page_map()
    llm = StubLLM(
        [
            # First response: empty answer in act mode -> retryable validation error.
            {"decision": "answer", "reason": "Forgot action", "answer": ""},
            # Second response: valid flat click decision.
            {
                "decision": "act",
                "action_type": "click",
                "target_id": "e4",
                "reason": "Open Learn more link",
            },
        ]
    )
    res = run_agent_step(
        AgentRequest(goal="Inspect additional details on this page", page_map=pm, mode="act", max_retries=1),
        llm=llm,
    )
    assert len(llm.calls) == 2
    assert "$defs" not in llm.calls[0]["schema"]
    assert res.status == "act"
    assert res.planned_action is not None
    assert res.planned_action.action.target_id == "e4"

    # Unknown element ID in flat schema is rejected cleanly.
    bad_llm = StubLLM(
        [
            {
                "decision": "act",
                "action_type": "click",
                "target_id": "e999",
                "reason": "Hallucinated ID",
            }
        ]
    )
    bad_res = run_agent_step(
        AgentRequest(goal="Inspect details", page_map=pm, mode="act", max_retries=0),
        llm=bad_llm,
    )
    assert bad_res.status == "stop"
    assert "unknown element id" in (bad_res.error or "").lower()


def test_idempotency_repeated_concurrent_and_ttl_expiration(tmp_path: Path) -> None:
    now = [1000.0]
    db = tmp_path / "idem.sqlite"
    mgr = AgentJobManager(
        db_path=db,
        idempotency_ttl_seconds=60.0,
        ttl_seconds=3600.0,
        time_fn=lambda: now[0],
    )
    counter = 0
    counter_lock = threading.Lock()

    def counted_task() -> AgentStepResponse:
        nonlocal counter
        time.sleep(0.05)
        with counter_lock:
            counter += 1
        return AgentStepResponse(
            intent="guide",
            status="guide",
            step=1,
            max_steps=8,
            guide_steps=[GuideStep(step_number=1, target_id="e4", instruction="Click e4.")],
        )

    # Fire 12 concurrent submissions with the exact same Idempotency-Key.
    with concurrent.futures.ThreadPoolExecutor(max_workers=12) as pool:
        results = list(
            pool.map(
                lambda _: mgr.submit_with_meta(counted_task, idempotency_key="req-abc-1"),
                range(12),
            )
        )

    job_ids = {r.job_id for r in results}
    assert len(job_ids) == 1
    assert sum(1 for r in results if not r.reused) == 1
    assert sum(1 for r in results if r.reused) == 11

    jid = next(iter(job_ids))
    deadline = time.time() + 3.0
    while time.time() < deadline:
        st = mgr.get(jid)
        if st and st.status == "completed":
            break
        time.sleep(0.02)
    assert counter == 1
    assert mgr.get_reused_count(jid) == 11

    # Repeating AFTER completion must reuse completed job without re-running task.
    repeat = mgr.submit_with_meta(counted_task, idempotency_key="req-abc-1")
    assert repeat.job_id == jid
    assert repeat.reused is True
    assert repeat.status == "completed"
    time.sleep(0.08)
    assert counter == 1

    # After idempotency TTL expires, caller may intentionally submit a fresh job.
    now[0] += 61.0
    after_ttl = mgr.submit_with_meta(counted_task, idempotency_key="req-abc-1")
    assert after_ttl.job_id != jid
    assert after_ttl.reused is False

    mgr.close()

    with pytest.raises(ValueError, match="Invalid Idempotency-Key"):
        validate_idempotency_key("bad key with spaces; drop table")


def test_sqlite_persistence_and_restart_interrupted_recovery(tmp_path: Path) -> None:
    db = tmp_path / "persist.sqlite"
    mgr1 = AgentJobManager(db_path=db)

    completed_id = mgr1.submit(
        lambda: AgentStepResponse(
            intent="guide",
            status="guide",
            step=1,
            max_steps=8,
            guide_steps=[GuideStep(step_number=1, target_id="e4", instruction="Done.")],
        ),
        idempotency_key="done-key",
    )
    deadline = time.time() + 2.0
    while time.time() < deadline:
        st = mgr1.get(completed_id)
        if st and st.status == "completed":
            break
        time.sleep(0.02)

    # Simulate an in-flight job interrupted mid-execution by closing DB before it finishes.
    release = threading.Event()
    started = threading.Event()

    def stuck_task() -> AgentStepResponse:
        started.set()
        release.wait(timeout=2.0)
        return AgentStepResponse(
            intent="guide",
            status="guide",
            step=1,
            max_steps=8,
            guide_steps=[GuideStep(step_number=1, instruction="Should never commit")],
        )

    inflight_id = mgr1.submit(stuck_task, idempotency_key="inflight-key")
    assert started.wait(timeout=2.0)
    time.sleep(0.05)
    mgr1.close()
    release.set()

    # Reopen manager as a brand-new backend process.
    mgr2 = AgentJobManager(db_path=db)
    completed_after = mgr2.get(completed_id)
    assert completed_after is not None
    assert completed_after.status == "completed"
    assert completed_after.result is not None
    assert completed_after.needs_reconciliation is False

    interrupted = mgr2.get(inflight_id)
    assert interrupted is not None
    assert interrupted.status == "interrupted"
    assert interrupted.needs_reconciliation is True
    assert "reconcile" in (interrupted.error or "").lower()

    # Submitting with the interrupted job's key must NOT auto-replay it!
    resubmit = mgr2.submit_with_meta(
        lambda: (_ for _ in ()).throw(AssertionError("Must not replay interrupted job")),
        idempotency_key="inflight-key",
    )
    assert resubmit.job_id == inflight_id
    assert resubmit.reused is True
    assert resubmit.status == "interrupted"
    assert len(mgr2.list_interrupted()) == 1
    mgr2.close()


def test_http_async_idempotency_header_endpoint(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    temp_mgr = AgentJobManager(db_path=tmp_path / "http_jobs.sqlite")
    monkeypatch.setattr(main_module, "default_job_manager", temp_mgr)
    calls = 0

    def fake_step(req: AgentRequest) -> AgentStepResponse:
        nonlocal calls
        calls += 1
        return AgentStepResponse(
            intent="clarify",
            status="clarify",
            step=req.step,
            max_steps=req.max_steps,
            clarification_question="Which one?",
        )

    monkeypatch.setattr(main_module, "run_agent_step", fake_step)
    client = TestClient(main_module.app)
    payload = {"goal": "click it", "page_map": sample_page_map().model_dump()}

    r1 = client.post("/agent/step/async", json=payload, headers={"Idempotency-Key": "http-key-1"})
    assert r1.status_code == 202
    assert r1.json()["reused"] is False
    jid = r1.json()["job_id"]

    r2 = client.post("/agent/step/async", json=payload, headers={"Idempotency-Key": "http-key-1"})
    assert r2.status_code == 202
    assert r2.json()["job_id"] == jid
    assert r2.json()["reused"] is True

    bad = client.post("/agent/step/async", json=payload, headers={"Idempotency-Key": "invalid key!"})
    assert bad.status_code == 400

    deadline = time.time() + 2.0
    while time.time() < deadline:
        st = client.get(f"/agent/jobs/{jid}")
        if st.json()["status"] == "completed":
            break
        time.sleep(0.02)
    assert calls == 1
    temp_mgr.close()
