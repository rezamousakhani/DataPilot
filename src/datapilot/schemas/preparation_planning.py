"""Strict request and response envelopes for AI preparation planning.

The model may return only a validated :class:`PreparationPlan` or one bounded
unsupported reason. A plan is still dataset-validated by the deterministic
preparation validator before the API returns it; nothing in this module
executes or applies a plan.
"""

from __future__ import annotations

from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, TypeAdapter

from datapilot.preparation.plan import PreparationPlan
from datapilot.schemas.assistant import UnsupportedEnvelope


class PreparationPlanningRequest(BaseModel):
    """Natural-language preparation request with an optional editable draft."""

    model_config = ConfigDict(extra="forbid", strict=True)

    question: str = Field(max_length=5000)
    current_plan: PreparationPlan | None = None


class PlannedPreparationEnvelope(BaseModel):
    """A model-proposed preparation plan awaiting deterministic validation."""

    model_config = ConfigDict(extra="forbid", strict=True)

    status: Literal["planned"]
    plan: PreparationPlan


PreparationPlanEnvelope = Annotated[
    PlannedPreparationEnvelope | UnsupportedEnvelope,
    Field(discriminator="status"),
]

PreparationPlanEnvelopeAdapter = TypeAdapter(PreparationPlanEnvelope)


__all__ = [
    "PlannedPreparationEnvelope",
    "PreparationPlanEnvelope",
    "PreparationPlanEnvelopeAdapter",
    "PreparationPlanningRequest",
]
