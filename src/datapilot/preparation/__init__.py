"""Deterministic data-preparation foundation.

This package defines the only data-operation vocabulary DataPilot accepts and
executes it with Pandas. It has no knowledge of HTTP, storage, Streamlit, or a
model provider: a caller supplies a frame and a validated
:class:`~datapilot.preparation.plan.PreparationPlan`, and receives a new frame
plus counts describing what changed.

Plans are immutable descriptions, not scripts. They are strictly validated in
two layers (shape, then dataset-aware schema simulation), and the source frame
is never modified.
"""

from datapilot.preparation.operations import (
    OperationEffect,
    PreparationResult,
    execute_plan,
)
from datapilot.preparation.plan import (
    MAX_OPERATIONS,
    PLAN_VERSION,
    PreparationPlan,
    canonical_json,
    canonical_payload,
    plan_hash,
)
from datapilot.preparation.validation import validate_plan

__all__ = [
    "MAX_OPERATIONS",
    "PLAN_VERSION",
    "OperationEffect",
    "PreparationPlan",
    "PreparationResult",
    "canonical_json",
    "canonical_payload",
    "execute_plan",
    "plan_hash",
    "validate_plan",
]
