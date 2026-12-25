"""Tests for Phase 2 ActionRequest and ActionResult Pydantic v2 schemas."""

from typing import Any

import pytest
from pydantic import TypeAdapter, ValidationError

from backend.app.schemas import ActionRequest, ActionResult

ACTION_ADAPTER = TypeAdapter(ActionRequest)


def sample_page_map() -> dict[str, Any]:
    return {
        "url": "https://example.com/",
        "title": "Example",
        "captured_at": "2026-12-25T08:30:00Z",
        "headings": [{"level": 1, "text": "Home"}],
        "elements": [
            {
                "id": "e1",
                "tag": "button",
                "role": "button",
                "name": "Continue",
                "input_type": None,
                "sensitive": False,
                "bbox": {"x": 10, "y": 20, "width": 100, "height": 32},
            }
        ],
        "truncated": False,
    }


@pytest.mark.parametrize(
    "payload",
    [
        {"action": "highlight", "target_id": "e1"},
        {"action": "highlight", "target_id": "e2", "duration_ms": 2000},
        {"action": "scroll", "target_id": "e1"},
        {"action": "scroll", "direction": "down", "amount": 400},
        {"action": "click", "target_id": "e1"},
        {"action": "type", "target_id": "e1", "text": "hello"},
        {"action": "type", "target_id": "e1", "text": " world", "clear": False},
        {"action": "select", "target_id": "e1", "value": "IN"},
        {"action": "navigate", "target": "url", "url": "/docs"},
        {
            "action": "navigate",
            "target": "url",
            "url": "https://example.org/page",
            "allow_cross_origin": True,
        },
        {"action": "navigate", "target": "back"},
        {"action": "navigate", "target": "forward"},
    ],
)
def test_valid_action_requests(payload: dict[str, Any]) -> None:
    parsed = ACTION_ADAPTER.validate_python(payload)
    assert parsed.action == payload["action"]


@pytest.mark.parametrize(
    "payload",
    [
        {"action": "unknown", "target_id": "e1"},
        {"action": "highlight", "target_id": "e0"},
        {"action": "highlight", "target_id": "e1", "duration_ms": 10},
        {"action": "highlight", "target_id": "e1", "extra": True},
        {"action": "scroll"},
        {"action": "scroll", "direction": "sideways"},
        {"action": "scroll", "direction": "down", "amount": 0},
        {"action": "click", "target_id": "btn1"},
        {"action": "click", "target_id": "e1", "text": "not allowed"},
        {"action": "type", "target_id": "e1"},
        {"action": "type", "target_id": "e1", "text": "a" * 10_001},
        {"action": "select", "target_id": "e1"},
        {"action": "navigate", "target": "url"},
        {"action": "navigate", "target": "url", "url": "javascript:alert(1)"},
        {"action": "navigate", "target": "url", "url": "data:text/html,hi"},
        {"action": "navigate", "target": "url", "url": "file:///etc/passwd"},
        {"action": "navigate", "target": "back", "url": "https://example.com"},
        {"action": "navigate", "target": "forward", "url": "/next"},
    ],
)
def test_invalid_action_requests_are_rejected(payload: dict[str, Any]) -> None:
    with pytest.raises(ValidationError):
        ACTION_ADAPTER.validate_python(payload)


def test_action_result_valid_and_invariants() -> None:
    ok_res = ActionResult.model_validate(
        {
            "ok": True,
            "action": "click",
            "target_id": "e1",
            "page_map": sample_page_map(),
        }
    )
    assert ok_res.ok is True
    assert ok_res.error is None

    err_res = ActionResult.model_validate(
        {
            "ok": False,
            "action": "type",
            "target_id": "e2",
            "error": "Refusing to type into sensitive field e2",
            "page_map": sample_page_map(),
        }
    )
    assert err_res.ok is False

    with pytest.raises(ValidationError, match="must not include error"):
        ActionResult.model_validate(
            {
                "ok": True,
                "action": "click",
                "target_id": "e1",
                "error": "should not exist",
                "page_map": sample_page_map(),
            }
        )

    with pytest.raises(ValidationError, match="non-empty error"):
        ActionResult.model_validate(
            {
                "ok": False,
                "action": "click",
                "target_id": "e1",
                "page_map": sample_page_map(),
            }
        )

    with pytest.raises(ValidationError):
        ActionResult.model_validate(
            {
                "ok": True,
                "action": "click",
                "extra": "forbidden",
                "page_map": sample_page_map(),
            }
        )


def test_action_json_schemas_include_discriminator_and_strict_objects() -> None:
    req_schema = ACTION_ADAPTER.json_schema()
    res_schema = ActionResult.model_json_schema()

    assert req_schema["discriminator"]["propertyName"] == "action"
    assert res_schema.get("additionalProperties") is False
    assert "page_map" in res_schema["required"]
