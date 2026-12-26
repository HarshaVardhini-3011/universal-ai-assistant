"""Local Ollama client using structured JSON outputs with retries and configurable thinking."""

from __future__ import annotations

import json
import os
import re
import time
from typing import Any, Callable, Protocol
from urllib.parse import urlparse

import httpx

DEFAULT_OLLAMA_BASE_URL = "http://127.0.0.1:11434"
DEFAULT_OLLAMA_MODEL = "qwen3.5:0.8b"
DEFAULT_OLLAMA_TIMEOUT = 90.0
DEFAULT_OLLAMA_MAX_RETRIES = 2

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


def _parse_bool_env(name: str, default: bool) -> bool:
    raw = os.environ.get(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


class OllamaClient:
    """HTTP client targeting a local Ollama instance's /api/chat endpoint."""

    def __init__(
        self,
        base_url: str | None = None,
        model: str | None = None,
        timeout_seconds: float | None = None,
        max_retries: int | None = None,
        think: bool | None = None,
        transport: httpx.BaseTransport | None = None,
        sleep_fn: Callable[[float], None] = time.sleep,
    ) -> None:
        raw_url = (
            base_url
            if base_url is not None
            else os.environ.get("OLLAMA_BASE_URL", DEFAULT_OLLAMA_BASE_URL)
        )
        self.base_url = _validate_base_url(raw_url)
        self.model = (
            model
            if model is not None
            else os.environ.get("OLLAMA_MODEL", DEFAULT_OLLAMA_MODEL)
        ).strip()
        if not self.model:
            raise ValueError("OLLAMA_MODEL must not be empty")
        self.timeout_seconds = (
            timeout_seconds
            if timeout_seconds is not None
            else float(os.environ.get("OLLAMA_TIMEOUT_SECONDS", str(DEFAULT_OLLAMA_TIMEOUT)))
        )
        raw_retries = (
            max_retries
            if max_retries is not None
            else int(os.environ.get("OLLAMA_MAX_RETRIES", str(DEFAULT_OLLAMA_MAX_RETRIES)))
        )
        if raw_retries < 0 or raw_retries > 5:
            raise ValueError("OLLAMA_MAX_RETRIES must be between 0 and 5")
        self.max_retries = raw_retries
        self.think = think if think is not None else _parse_bool_env("OLLAMA_THINK", False)
        self._transport = transport
        self._sleep_fn = sleep_fn

    def chat_json(self, messages: list[dict[str, str]], schema: dict[str, Any]) -> dict[str, Any]:
        """Send chat messages to local Ollama with bounded retries and parse strict JSON."""
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "stream": False,
            "format": schema,
            "think": self.think,
            "options": {"temperature": 0},
        }
        url = f"{self.base_url}/api/chat"
        last_error: OllamaError | None = None

        for attempt in range(self.max_retries + 1):
            try:
                with httpx.Client(timeout=self.timeout_seconds, transport=self._transport) as client:
                    response = client.post(url, json=payload)
            except httpx.HTTPError as exc:
                last_error = OllamaError(
                    f"Could not reach local Ollama at {self.base_url} (attempt {attempt + 1}/{self.max_retries + 1}): {type(exc).__name__}"
                )
                if attempt < self.max_retries:
                    self._sleep_fn(0.5 * (2**attempt))
                    continue
                raise last_error from exc

            if response.status_code >= 500:
                last_error = OllamaError(
                    f"Ollama returned HTTP {response.status_code} (attempt {attempt + 1}/{self.max_retries + 1})"
                )
                if attempt < self.max_retries:
                    self._sleep_fn(0.5 * (2**attempt))
                    continue
                raise last_error

            if response.status_code >= 400:
                # Deterministic client error (e.g. 404 model not found): do not retry.
                raise OllamaError(
                    f"Ollama returned HTTP {response.status_code}: {response.text[:200]}"
                )

            try:
                data = response.json()
            except ValueError as exc:
                last_error = OllamaError("Ollama returned non-JSON envelope")
                if attempt < self.max_retries:
                    self._sleep_fn(0.5 * (2**attempt))
                    continue
                raise last_error from exc

            message = data.get("message") if isinstance(data, dict) else None
            content = message.get("content") if isinstance(message, dict) else None
            if not isinstance(content, str) or not content.strip():
                last_error = OllamaError("Ollama returned an empty message content")
                if attempt < self.max_retries:
                    self._sleep_fn(0.5 * (2**attempt))
                    continue
                raise last_error

            cleaned = _strip_markdown_fence(content)
            try:
                parsed = json.loads(cleaned)
            except ValueError as exc:
                last_error = OllamaError("Ollama message content was not valid JSON")
                if attempt < self.max_retries:
                    self._sleep_fn(0.5 * (2**attempt))
                    continue
                raise last_error from exc

            if not isinstance(parsed, dict):
                last_error = OllamaError("Ollama JSON output must be an object")
                if attempt < self.max_retries:
                    self._sleep_fn(0.5 * (2**attempt))
                    continue
                raise last_error

            return parsed

        raise last_error or OllamaError("Ollama request failed after retries")


def get_default_ollama_client() -> OllamaClient:
    """Create an OllamaClient configured from environment variables."""
    return OllamaClient()
