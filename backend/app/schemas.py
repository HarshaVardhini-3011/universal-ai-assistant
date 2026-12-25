"""Pydantic JSON schemas for messages between extension and backend."""

from typing import Annotated, Literal
from urllib.parse import urlparse

from pydantic import BaseModel, ConfigDict, Field, model_validator

ELEMENT_ID_PATTERN = r"^e[1-9]\d*$"


class HealthResponse(BaseModel):
    """Response payload for GET /health."""

    model_config = ConfigDict(extra="forbid")

    status: Literal["ok"] = "ok"


class EchoRequest(BaseModel):
    """Request payload for POST /echo."""

    model_config = ConfigDict(extra="forbid")

    message: str = Field(
        ...,
        min_length=1,
        max_length=10_000,
        description="Plain-text user message treated strictly as untrusted data.",
    )


class EchoResponse(BaseModel):
    """Response payload for POST /echo."""

    model_config = ConfigDict(extra="forbid")

    reply: str = Field(
        ...,
        description="Echoed reply string to render strictly as plain text.",
    )


class BoundingBox(BaseModel):
    """Viewport bounding box of an element in CSS pixels."""

    model_config = ConfigDict(extra="forbid")

    x: float
    y: float
    width: float = Field(..., ge=0)
    height: float = Field(..., ge=0)


class Heading(BaseModel):
    """Visible heading (h1-h3) extracted from the page."""

    model_config = ConfigDict(extra="forbid")

    level: Literal[1, 2, 3]
    text: str = Field(..., max_length=300)


class InteractiveElement(BaseModel):
    """Visible interactive element extracted from the page."""

    model_config = ConfigDict(extra="forbid")

    id: str = Field(..., pattern=ELEMENT_ID_PATTERN)
    tag: str = Field(..., min_length=1, max_length=40)
    role: str = Field(..., min_length=1, max_length=40)
    name: str = Field(..., max_length=200)
    input_type: str | None = Field(default=None, max_length=40)
    sensitive: bool = False
    value: str | None = Field(default=None, max_length=200)
    bbox: BoundingBox

    @model_validator(mode="after")
    def reject_sensitive_value(self) -> "InteractiveElement":
        if self.sensitive and self.value is not None:
            raise ValueError("Sensitive elements must not include a value")
        return self


class PageMap(BaseModel):
    """Compact redacted representation of the current web page."""

    model_config = ConfigDict(extra="forbid")

    url: str = Field(..., min_length=1, max_length=2048)
    title: str = Field(..., max_length=500)
    captured_at: str = Field(..., min_length=1, max_length=64)
    headings: list[Heading] = Field(default_factory=list, max_length=100)
    elements: list[InteractiveElement] = Field(default_factory=list, max_length=300)
    truncated: bool = False


ActionType = Literal["highlight", "scroll", "click", "type", "select", "navigate"]
ScrollDirection = Literal["up", "down", "top", "bottom"]
NavigateTarget = Literal["url", "back", "forward"]


class HighlightAction(BaseModel):
    """Temporarily outline an interactive element without permanent DOM mutation."""

    model_config = ConfigDict(extra="forbid")

    action: Literal["highlight"]
    target_id: str = Field(..., pattern=ELEMENT_ID_PATTERN)
    duration_ms: int = Field(default=1500, ge=100, le=10_000)


class ScrollAction(BaseModel):
    """Scroll an element into view or scroll the viewport."""

    model_config = ConfigDict(extra="forbid")

    action: Literal["scroll"]
    target_id: str | None = Field(default=None, pattern=ELEMENT_ID_PATTERN)
    direction: ScrollDirection | None = None
    amount: int | None = Field(default=None, ge=1, le=5_000)

    @model_validator(mode="after")
    def require_target_or_direction(self) -> "ScrollAction":
        if self.target_id is None and self.direction is None:
            raise ValueError("scroll requires either target_id or direction")
        return self


class ClickAction(BaseModel):
    """Click a visible, enabled interactive element by temporary ID."""

    model_config = ConfigDict(extra="forbid")

    action: Literal["click"]
    target_id: str = Field(..., pattern=ELEMENT_ID_PATTERN)


class TypeAction(BaseModel):
    """Fill text into a non-sensitive input or textarea by temporary ID."""

    model_config = ConfigDict(extra="forbid")

    action: Literal["type"]
    target_id: str = Field(..., pattern=ELEMENT_ID_PATTERN)
    text: str = Field(..., max_length=10_000)
    clear: bool = True


class SelectAction(BaseModel):
    """Choose an option in a non-sensitive <select> element by temporary ID."""

    model_config = ConfigDict(extra="forbid")

    action: Literal["select"]
    target_id: str = Field(..., pattern=ELEMENT_ID_PATTERN)
    value: str = Field(..., max_length=500)


def _is_allowed_navigation_url(raw_url: str) -> bool:
    stripped = raw_url.strip()
    if not stripped:
        return False
    if any(ord(ch) < 32 or ord(ch) == 127 for ch in stripped):
        return False
    parsed = urlparse(stripped)
    if parsed.scheme and parsed.scheme.lower() not in {"http", "https"}:
        return False
    return True


class NavigateAction(BaseModel):
    """Navigate to an http(s) URL (same-origin by default) or browser history."""

    model_config = ConfigDict(extra="forbid")

    action: Literal["navigate"]
    target: NavigateTarget
    url: str | None = Field(default=None, max_length=2048)
    allow_cross_origin: bool = False

    @model_validator(mode="after")
    def validate_navigation_target(self) -> "NavigateAction":
        if self.target == "url":
            if self.url is None or not self.url.strip():
                raise ValueError("navigate with target='url' requires a non-empty url")
            if not _is_allowed_navigation_url(self.url):
                raise ValueError("navigate url must be relative or use http/https scheme")
        else:
            if self.url is not None:
                raise ValueError("navigate with target='back' or 'forward' must not include url")
        return self


ActionRequest = Annotated[
    HighlightAction | ScrollAction | ClickAction | TypeAction | SelectAction | NavigateAction,
    Field(discriminator="action"),
]


class ActionResult(BaseModel):
    """Structured result returned after executing any action, with a fresh PageMap."""

    model_config = ConfigDict(extra="forbid")

    ok: bool
    action: ActionType
    target_id: str | None = Field(default=None, pattern=ELEMENT_ID_PATTERN)
    error: str | None = Field(default=None, max_length=500)
    page_map: PageMap

    @model_validator(mode="after")
    def validate_outcome_fields(self) -> "ActionResult":
        if self.ok and self.error is not None:
            raise ValueError("Successful ActionResult must not include error")
        if not self.ok and (self.error is None or not self.error.strip()):
            raise ValueError("Failed ActionResult must include a non-empty error")
        return self
