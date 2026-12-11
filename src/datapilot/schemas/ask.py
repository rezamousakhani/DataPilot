"""Request and response contracts for the ``/ask`` orchestration endpoint.

One question produces one of two shapes: an answered envelope carrying the
validated plan, the deterministic result, and the rendered explanation, or an
explicit unsupported envelope carrying an approved reason code. Both are strict
and reject unknown fields, so nothing outside the contract can be smuggled into
a response.

``AskAnalysis`` is a deliberate projection of
:class:`~datapilot.analysis.results.AnalysisResult` rather than the model
itself: the execution block (generated statement, parameter count, duration) is
not part of the answer, and this endpoint does not publish it.
"""

from __future__ import annotations

from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from datapilot.analysis.plan import (
    Aggregation,
    AnalysisOperation,
    AnalysisPlan,
    ColumnName,
    MAX_RESULT_ROWS,
    DateGrouping,
    SortSpec,
)
from datapilot.analysis.results import AnalysisResult, AppliedFilter
from datapilot.schemas.assistant import UnsupportedReason
from datapilot.schemas.explanation import RenderedExplanation


class AskRequest(BaseModel):
    """A natural-language question to plan, execute, and explain."""

    model_config = ConfigDict(extra="forbid", strict=True)

    question: str = Field(max_length=5000)


class AskAnalysis(BaseModel):
    """The deterministic result, without engine internals."""

    model_config = ConfigDict(extra="forbid")

    operation: str
    columns_used: list[str]
    group_by: list[str]
    date_grouping: DateGrouping | None
    #: Column and operator only; a bound filter value is never echoed.
    filters_applied: list[AppliedFilter]
    source_row_count: int
    matched_row_count: int
    result_row_count: int
    rows: list[dict[str, Any]]
    truncated: bool
    row_limit: int
    evidence: list[str]
    limitations: list[str]

    @classmethod
    def from_result(cls, result: AnalysisResult) -> AskAnalysis:
        """Project one computed result into the response shape."""

        return cls(
            operation=result.operation,
            columns_used=list(result.columns_used),
            group_by=list(result.group_by),
            date_grouping=result.date_grouping,
            filters_applied=list(result.filters_applied),
            source_row_count=result.source_row_count,
            matched_row_count=result.matched_row_count,
            result_row_count=result.result_row_count,
            rows=[dict(row) for row in result.rows],
            truncated=result.execution.truncated,
            row_limit=result.execution.row_limit,
            evidence=list(result.evidence),
            limitations=list(result.limitations),
        )


class AskPlan(BaseModel):
    """Public plan summary; deliberately not an executable AnalysisPlan.

    Filter values remain on the internal validated plan only. The /plan endpoint
    still returns its full executable contract for backward compatibility.
    """

    model_config = ConfigDict(extra="forbid", strict=True)

    operation: AnalysisOperation
    column: ColumnName | None
    aggregations: list[Aggregation]
    group_by: list[ColumnName]
    date_grouping: DateGrouping | None
    filters: list[AppliedFilter]
    sort: list[SortSpec]
    limit: int = Field(ge=1, le=MAX_RESULT_ROWS)

    @classmethod
    def from_plan(cls, plan: AnalysisPlan) -> AskPlan:
        """Allowlist the public fields without altering the executed plan."""

        return cls(
            operation=plan.operation,
            column=plan.column,
            aggregations=list(plan.aggregations),
            group_by=list(plan.group_by),
            date_grouping=plan.date_grouping,
            filters=[
                AppliedFilter(column=item.column, operator=item.operator)
                for item in plan.filters
            ],
            sort=list(plan.sort),
            limit=plan.limit,
        )


class AskAnswered(BaseModel):
    """A question that was planned, executed, and explained."""

    model_config = ConfigDict(extra="forbid")

    status: Literal["answered"]
    plan: AskPlan
    analysis: AskAnalysis
    explanation: RenderedExplanation


class AskUnsupported(BaseModel):
    """A question that was explicitly refused before any execution."""

    model_config = ConfigDict(extra="forbid")

    status: Literal["unsupported"]
    reason_code: UnsupportedReason


AskResponse = Annotated[
    AskAnswered | AskUnsupported,
    Field(discriminator="status"),
]

__all__ = [
    "AskAnalysis",
    "AskAnswered",
    "AskRequest",
    "AskPlan",
    "AskResponse",
    "AskUnsupported",
]
