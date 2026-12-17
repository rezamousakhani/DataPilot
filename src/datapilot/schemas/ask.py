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

from datapilot.analysis.pipeline import AnalysisPipeline
from datapilot.analysis.plan import (
    Aggregation,
    AnalysisOperation,
    AnalysisPlan,
    ColumnName,
    MAX_PIPELINE_STEPS,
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


class AskStepPlan(BaseModel):
    """Public summary of one single-step plan without bound filter values."""

    model_config = ConfigDict(extra="forbid", strict=True)

    operation: AnalysisOperation
    column: ColumnName | None
    second_column: ColumnName | None = None
    sample: bool | None = None
    percentile: float | None = None
    aggregations: list[Aggregation]
    group_by: list[ColumnName]
    date_grouping: DateGrouping | None
    filters: list[AppliedFilter]
    sort: list[SortSpec]
    limit: int = Field(ge=1, le=MAX_RESULT_ROWS)

    @classmethod
    def from_plan(cls, plan: AnalysisPlan) -> "AskStepPlan":
        """Allowlist the public fields without altering the executed plan."""

        return cls(
            operation=plan.operation,
            column=plan.column,
            second_column=plan.second_column,
            sample=(
                plan.sample is not False
                if plan.operation in {"stddev", "variance"}
                else None
            ),
            percentile=plan.percentile,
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


class AskPipelineStep(BaseModel):
    """Public summary of one pipeline step and its declared input."""

    model_config = ConfigDict(extra="forbid", strict=True)

    step_id: str
    input: str
    plan: AskStepPlan


class AskPlan(AskStepPlan):
    """Public plan summary; deliberately not an executable AnalysisPlan.

    Filter values remain on the internal validated plan only. The /plan endpoint
    still returns its full executable contract for backward compatibility. A
    pipeline is represented with operation ``pipeline`` and a list of step
    summaries; single-step responses retain their existing shape.
    """

    operation: AnalysisOperation | Literal["pipeline"]
    steps: list[AskPipelineStep] = Field(
        default_factory=list, max_length=MAX_PIPELINE_STEPS
    )
    final_step_id: str | None = None

    @classmethod
    def from_plan(cls, plan: AnalysisPlan) -> "AskPlan":
        return cls(
            operation=plan.operation,
            column=plan.column,
            second_column=plan.second_column,
            sample=(
                plan.sample is not False
                if plan.operation in {"stddev", "variance"}
                else None
            ),
            percentile=plan.percentile,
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

    @classmethod
    def from_pipeline(cls, pipeline: AnalysisPipeline) -> "AskPlan":
        final_step = pipeline.steps[-1]
        return cls(
            operation="pipeline",
            column=None,
            second_column=None,
            sample=None,
            percentile=None,
            aggregations=[],
            group_by=[],
            date_grouping=None,
            filters=[],
            sort=[],
            limit=final_step.plan.limit,
            steps=[
                AskPipelineStep(
                    step_id=step.id,
                    input=step.input,
                    plan=AskStepPlan.from_plan(step.plan),
                )
                for step in pipeline.steps
            ],
            final_step_id=final_step.id,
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


class ConversationTurnResponse(BaseModel):
    """One completed turn in a dataset's bounded conversation context."""

    model_config = ConfigDict(extra="forbid")

    question: str
    assistant: str


class ConversationResponse(BaseModel):
    """The bounded conversation context currently active for one dataset."""

    model_config = ConfigDict(extra="forbid")

    dataset_id: str
    turns: list[ConversationTurnResponse]


AskResponse = Annotated[
    AskAnswered | AskUnsupported,
    Field(discriminator="status"),
]

__all__ = [
    "AskAnalysis",
    "AskAnswered",
    "AskPipelineStep",
    "AskRequest",
    "AskPlan",
    "AskResponse",
    "AskStepPlan",
    "AskUnsupported",
    "ConversationResponse",
    "ConversationTurnResponse",
]
