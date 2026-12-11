"""Request contracts for the AI assistant endpoints."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field


class PlanningRequest(BaseModel):
    """A natural-language question to be converted into an analysis plan.

    The hard API limit bounds the request body. The configured, possibly
    smaller limit is enforced by ``PlanningService`` so that empty and
    whitespace-only questions also produce the AI-layer client error.
    """

    model_config = ConfigDict(extra="forbid", strict=True)

    question: str = Field(max_length=5000)
