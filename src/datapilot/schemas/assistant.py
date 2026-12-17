"""Strict planning envelopes for the AI assistant layer.

The model may return exactly one of two shapes: a validated analysis plan or
an explicit unsupported outcome. Both are strict and reject unknown fields, so
free-form text, SQL, code, confidence, or numeric answers cannot be smuggled
into the planning contract.
"""

from __future__ import annotations

from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, TypeAdapter

from datapilot.analysis.pipeline import AnalysisPipeline
from datapilot.analysis.plan import AnalysisPlan

UnsupportedReason = Literal[
    "unsupported_operation",
    "ambiguous_question",
    "insufficient_dataset_context",
    "unsupported_data_type",
]


class PlannedEnvelope(BaseModel):
    """A model-proposed analysis plan that still requires dataset validation."""

    model_config = ConfigDict(extra="forbid", strict=True)

    status: Literal["planned"]
    plan: AnalysisPlan | AnalysisPipeline


class UnsupportedEnvelope(BaseModel):
    """An explicit refusal with a bounded, enumerated reason code."""

    model_config = ConfigDict(extra="forbid", strict=True)

    status: Literal["unsupported"]
    reason_code: UnsupportedReason


PlanEnvelope = Annotated[
    PlannedEnvelope | UnsupportedEnvelope,
    Field(discriminator="status"),
]

PlanEnvelopeAdapter = TypeAdapter(PlanEnvelope)


class AnalysisPlanValidation(BaseModel):
    """Read-only result of validating a plan against one stored dataset.

    A malformed plan shape is still a 422; this contract describes only the
    dataset-aware outcome for an otherwise well-formed plan.
    """

    model_config = ConfigDict(extra="forbid")

    dataset_id: str
    valid: bool
    reason: str | None = None


__all__ = [
    "AnalysisPlanValidation",
    "PlanEnvelope",
    "PlanEnvelopeAdapter",
    "PlannedEnvelope",
    "UnsupportedEnvelope",
    "UnsupportedReason",
]
