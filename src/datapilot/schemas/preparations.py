"""Response models for the preparation preview endpoint.

A preview is a *description* of what a plan would do. It never represents a
stored dataset, so it carries no derived identifier: the source id and the
canonical plan hash are enough to identify exactly what was previewed.

The sample is bounded by the caller's ``limit`` and by the route's own maximum,
and every cell passes through the ingestion serialization utility, so a preview
cannot emit a value that would not survive a real upload.
"""

from __future__ import annotations

from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from datapilot.preparation.plan import PreparationPlan
from datapilot.schemas.datasets import ColumnSchema


class PreviewDimensions(BaseModel):
    """A row and column count, for the source or the result."""

    model_config = ConfigDict(extra="forbid")

    row_count: int
    column_count: int


class PreparationEffect(BaseModel):
    """What one operation did, in counts and column names only."""

    model_config = ConfigDict(extra="forbid")

    kind: str
    rows_before: int
    rows_after: int
    columns_before: list[str]
    columns_after: list[str]


#: Why a preview may carry a note. Each is a fact about this response, not a
#: judgement about the data.
PreviewWarningCode = Literal["sample_truncated"]


class PreviewWarning(BaseModel):
    """One bounded note about the preview itself."""

    model_config = ConfigDict(extra="forbid")

    code: PreviewWarningCode
    message: str


class PreparationPreviewResponse(BaseModel):
    """The deterministic result of applying a plan, without persisting it."""

    model_config = ConfigDict(extra="forbid")

    dataset_id: str
    plan_hash: str
    source: PreviewDimensions
    result: PreviewDimensions
    #: The resulting schema, in result column order.
    columns: list[ColumnSchema]
    rows: list[dict[str, Any]]
    returned_rows: int
    #: True when the result has more rows than the sample returned.
    truncated: bool
    effects: list[PreparationEffect]
    warnings: list[PreviewWarning]


class PreparationApplyRequest(BaseModel):
    """One plan to persist, under a client-chosen idempotency key."""

    model_config = ConfigDict(extra="forbid", strict=True)

    #: Bounded and character-restricted so it can key a persisted record.
    operation_id: str = Field(
        min_length=8,
        max_length=64,
        pattern=r"^[A-Za-z0-9_-]+$",
    )
    plan: PreparationPlan


class PreparationApplyResponse(BaseModel):
    """The version an apply produced, or the one it replayed."""

    model_config = ConfigDict(extra="forbid")

    #: The new (or previously created) dataset version.
    dataset_id: str
    parent_dataset_id: str
    plan_hash: str
    operation_id: str
    #: False when this request replayed an earlier apply of the same operation.
    created: bool
    source: PreviewDimensions
    result: PreviewDimensions
    effects: list[PreparationEffect]


class DatasetVersion(BaseModel):
    """One entry in a dataset's version chain."""

    model_config = ConfigDict(extra="forbid")

    dataset_id: str
    parent_dataset_id: str | None
    plan_hash: str | None
    operation_id: str | None
    created_at: datetime
    #: True for the uploaded dataset that begins the chain.
    is_source: bool


class DatasetVersionsResponse(BaseModel):
    """A version chain, oldest first."""

    model_config = ConfigDict(extra="forbid")

    dataset_id: str
    #: False when the walk stopped before reaching an uploaded source.
    complete: bool
    versions: list[DatasetVersion]


__all__ = [
    "DatasetVersion",
    "DatasetVersionsResponse",
    "PreparationApplyRequest",
    "PreparationApplyResponse",
    "PreparationEffect",
    "PreparationPreviewResponse",
    "PreviewDimensions",
    "PreviewWarning",
    "PreviewWarningCode",
]
