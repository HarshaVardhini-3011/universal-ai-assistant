"""Pydantic JSON schemas for messages between extension and backend."""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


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
