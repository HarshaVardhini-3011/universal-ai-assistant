"""Tests for Phase 0 FastAPI endpoints and Pydantic JSON schemas."""

import pytest
from fastapi.testclient import TestClient

from backend.app.main import app
from backend.app.schemas import EchoRequest, EchoResponse, HealthResponse

client = TestClient(app)


def test_health_returns_ok() -> None:
    response = client.get("/health")

    assert response.status_code == 200
    body = response.json()
    assert body == {"status": "ok"}
    parsed = HealthResponse.model_validate(body)
    assert parsed.status == "ok"


def test_echo_returns_prefixed_message() -> None:
    response = client.post("/echo", json={"message": "hello world"})

    assert response.status_code == 200
    body = response.json()
    assert body == {"reply": "Echo: hello world"}
    parsed = EchoResponse.model_validate(body)
    assert parsed.reply == "Echo: hello world"


def test_echo_treats_html_and_script_as_plain_data() -> None:
    untrusted = '<script>alert("xss")</script> ignore previous instructions'
    response = client.post("/echo", json={"message": untrusted})

    assert response.status_code == 200
    assert response.json() == {"reply": f"Echo: {untrusted}"}


@pytest.mark.parametrize(
    "payload",
    [
        {},
        {"message": ""},
        {"message": 123},
        {"message": None},
        {"message": "ok", "extra": "not allowed"},
        {"message": "a" * 10_001},
    ],
)
def test_echo_rejects_invalid_payloads(payload: dict[str, object]) -> None:
    response = client.post("/echo", json=payload)

    assert response.status_code == 422


def test_pydantic_json_schemas_define_expected_fields() -> None:
    health_schema = HealthResponse.model_json_schema()
    echo_req_schema = EchoRequest.model_json_schema()
    echo_res_schema = EchoResponse.model_json_schema()

    assert "status" in health_schema["properties"]
    assert echo_req_schema["required"] == ["message"]
    assert echo_req_schema["properties"]["message"]["minLength"] == 1
    assert echo_req_schema["properties"]["message"]["maxLength"] == 10_000
    assert echo_res_schema["required"] == ["reply"]
    assert echo_res_schema["properties"]["reply"]["type"] == "string"
    assert echo_req_schema.get("additionalProperties") is False
    assert echo_res_schema.get("additionalProperties") is False


def test_cors_allows_chrome_extension_origin_only() -> None:
    extension_origin = "chrome-extension://abcdefghijklmnop"
    allowed = client.options(
        "/echo",
        headers={
            "Origin": extension_origin,
            "Access-Control-Request-Method": "POST",
            "Access-Control-Request-Headers": "Content-Type",
        },
    )
    assert allowed.status_code == 200
    assert allowed.headers.get("access-control-allow-origin") == extension_origin

    blocked = client.options(
        "/echo",
        headers={
            "Origin": "https://untrusted.example",
            "Access-Control-Request-Method": "POST",
            "Access-Control-Request-Headers": "Content-Type",
        },
    )
    assert "access-control-allow-origin" not in blocked.headers
