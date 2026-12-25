"""Local Ollama client using structured JSON outputs (zero paid APIs)."""

from __future__ import annotations

import json
import os
import re
from typing import Any, Protocol
from urllib.parse import urlparse

import httpx

DEFAULT_OLLAMA_BASE_URL = "http://127.0.0.1:11434"
DEFAULT_OLLAMA_MODEL = "qwen3.5"
DEFAULT_OLLAMA_TIMEOUT = 60.0

_FENCE_RE = re.compile(r"^```(?:json)?\s*(.*?)\s*```$", re.DOTALL | re.IGNORECASE)


class OllamaError(RuntimeError):
    """Raised when local Ollama is unreachable, errors, or returns invalid JSON."""


class LLMClient(Protocol):
    """Protocol for structured-JSON local LLM clients."""

    def chat_json(self, messages: list[dict[str, str]], schema: dict[str, Any]) -> dict[str, Any]: ...


def _strip_markdown_fence(raw: str) -> str:
    text = raw.strip()
    match = _FENCE_RE.match(text)
    return match.group(1).strip() if match else text


def _validate_base_url(base_url: str) -> str:
    cleaned = base_url.strip().rstrip("/")
    parsed = urlparse(cleaned)
    if parsed.scheme.lower() not in {"http", "https"} or not parsed.netloc:
        raise ValueError(f"Invalid OLLAMA_BASE_URL: {base_url!r}")
    return cleaned


class OllamaClient:
    """HTTP client targeting a local Ollama instance's /api/chat endpoint."""

    def __init__(
        self,
        base_url: str | None = None,
        model: str | None = None,
        timeout_seconds: float | None = None,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        raw_url = base_url if base_url is not None else os.environ.get("OLLAMA_BASE_URL", DEFAULT_OLLAMA_BASE_URL)
        self.base_url = _validate_base_url(raw_url)
        self.model = (
            model if model is not None else os.environ.get("OLLAMA_MODEL", DEFAULT_OLLAMA_MODEL)
        ).strip()
        if not self.model:
            raise ValueError("OLLAMA_MODEL must not be empty")
        raw_timeout = (
            timeout_seconds
            if timeout_seconds is not None
            else float(os.environ.get("OLLAMA_TIMEOUT_SECONDS", str(DEFAULT_OLLAMA_TIMEOUT)))
        )
        self.timeout_seconds = raw_timeout
        self._transport = transport

    def chat_json(self, messages: list[dict[str, str]], schema: dict[str, Any]) -> dict[str, Any]:
        """Send chat messages to local Ollama and parse the JSON-schema-constrained reply."""
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "stream": False,
            "format": schema,
            "options": {"temperature": 0},
        }
        url = f"{self.base_url}/api/chat"
        try:
            with httpx.Client(timeout=self.timeout_seconds, transport=self._transport) as client:
                response = client.post(url, json=payload)
        except httpx.HTTPError as exc:
            raise OllamaError(
                f"Could not reach local Ollama at {self.base_url} (is 'ollama serve' running?): {exc}"
            ) from exc

        if response.status_code >= 400:
            raise OllamaError(
                f"Ollama returned HTTP {response.status_code}: {response.text[:200]}"
            )

        try:
            data = response.json()
        except ValueError as exc:
            raise OllamaError("Ollama returned non-JSON envelope") from exc

        message = data.get("message") if isinstance(data, dict) else None
        content = message.get("content") if isinstance(message, dict) else None
        if not isinstance(content, str) or not content.strip():
            raise OllamaError("Ollama returned an empty message content")

        cleaned = _strip_markdown_fence(content)
        try:
            parsed = json.loads(cleaned)
        except ValueError as exc:
            raise OllamaError("Ollama message content was not valid JSON") from exc

        if not isinstance(parsed, dict):
            raise OllamaError("Ollama JSON output must be an object")
        return parsed


def get_default_ollama_client() -> OllamaClient:
    """Create an OllamaClient configured from environment variables."""
    return OllamaClient()
