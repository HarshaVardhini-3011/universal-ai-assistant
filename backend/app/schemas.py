"""Pydantic JSON schemas for messages between extension and backend."""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator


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

    id: str = Field(..., pattern=r"^e[1-9]\d*$")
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
