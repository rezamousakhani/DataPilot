"""Structured analysis results.

Every numeric value in :attr:`AnalysisResult.rows` was produced by DuckDB from
the stored dataset snapshot. The accompanying ``evidence`` and ``execution``
fields make that traceable: the generated statement, the row limit, the number
of bound parameters, and whether the result was truncated.

Public exposure decision
------------------------
``execution.sql`` is public: it is compiler-generated, contains only ``?``
placeholders, and the only identifiers in it are the caller's own column names,
which are already returned in ``columns_used``.

``execution.parameters`` is **not** public. Bound parameters are the caller's
own filter values and can contain business identifiers or personal data; echoing
them back widens the blast radius of a logged or cached response without adding
traceability. For the same reason ``filters_applied`` carries only the column
and operator, and raw bound values are written to neither the public response
nor application logs. ``parameter_count`` preserves the shape of the statement
for debugging without disclosing any value.
"""

from __future__ import annotations

import math
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from datapilot.analysis.plan import (
    GROUPED_OPERATIONS,
    MAX_PIPELINE_STEPS,
    MAX_RESULT_ROWS,
    DateGrouping,
)


def _is_json_safe(value: Any) -> bool:
    if value is None or isinstance(value, (str, bool)):
        return True
    if isinstance(value, int):
        return True
    if isinstance(value, float):
        return math.isfinite(value)
    if isinstance(value, (list, tuple)):
        return all(_is_json_safe(item) for item in value)
    if isinstance(value, dict):
        return all(
            isinstance(key, str) and _is_json_safe(item)
            for key, item in value.items()
        )
    return False


class AppliedFilter(BaseModel):
    """Metadata for one applied filter, without the sensitive bound value."""

    model_config = ConfigDict(extra="forbid")

    column: str
    operator: str


class ExecutionMetadata(BaseModel):
    """How the result was produced, in reproducible terms."""

    model_config = ConfigDict(extra="forbid")

    engine: Literal["duckdb"] = "duckdb"
    duration_ms: float = Field(ge=0)
    sql: str
    parameter_count: int = Field(ge=0)
    row_limit: int = Field(ge=1, le=MAX_RESULT_ROWS)
    truncated: bool

    @field_validator("duration_ms")
    @classmethod
    def require_finite_duration(cls, value: float) -> float:
        if not math.isfinite(value):
            raise ValueError("duration_ms must be a finite number")
        return value


class AnalysisResult(BaseModel):
    """A deterministic answer to one analysis plan."""

    model_config = ConfigDict(extra="forbid")

    dataset_id: str
    operation: str
    columns_used: list[str]
    group_by: list[str]
    date_grouping: DateGrouping | None
    filters_applied: list[AppliedFilter]
    source_row_count: int = Field(ge=0)
    matched_row_count: int = Field(ge=0)
    result_row_count: int = Field(ge=0)
    rows: list[dict[str, Any]]
    execution: ExecutionMetadata
    evidence: list[str]
    limitations: list[str]
    #: Where the analysed rows came from. ``"dataset"`` means the stored
    #: dataset snapshot; any other value names the pipeline step whose bounded
    #: output was this result's input. Excluded from serialization so the
    #: single-step ``/analysis`` response shape is unchanged.
    input_source: str = Field(default="dataset", max_length=32, exclude=True)
    #: Stored dataset row count when ``input_source`` names a pipeline step.
    dataset_row_count: int | None = Field(default=None, ge=0, exclude=True)

    @field_validator("rows")
    @classmethod
    def require_json_safe_rows(
        cls, rows: list[dict[str, Any]]
    ) -> list[dict[str, Any]]:
        for row in rows:
            for key, value in row.items():
                if not isinstance(key, str):
                    raise ValueError("row keys must be strings")
                if not _is_json_safe(value):
                    raise ValueError(
                        "row values must be JSON-safe scalars, not "
                        f"{type(value).__name__}"
                    )
        return rows

    @model_validator(mode="after")
    def check_row_count_invariants(self) -> AnalysisResult:
        if self.result_row_count != len(self.rows):
            raise ValueError(
                "result_row_count must equal the number of returned rows"
            )
        if self.matched_row_count > self.source_row_count:
            raise ValueError(
                "matched_row_count cannot exceed source_row_count"
            )
        if self.result_row_count > self.execution.row_limit:
            raise ValueError(
                "result_row_count cannot exceed execution.row_limit"
            )
        if (
            self.operation in GROUPED_OPERATIONS
            and self.result_row_count > self.matched_row_count
        ):
            raise ValueError(
                "a grouped result cannot contain more rows than matched rows"
            )
        if (
            self.execution.truncated
            and self.result_row_count != self.execution.row_limit
        ):
            raise ValueError(
                "a truncated result must return exactly row_limit rows"
            )
        return self


class PipelineExecutionMetadata(BaseModel):
    """How the complete pipeline was produced, without exposing parameters."""

    model_config = ConfigDict(extra="forbid")

    engine: Literal["duckdb"] = "duckdb"
    duration_ms: float = Field(ge=0)
    step_count: int = Field(ge=1, le=MAX_PIPELINE_STEPS)
    truncated: bool

    @field_validator("duration_ms")
    @classmethod
    def require_finite_duration(cls, value: float) -> float:
        if not math.isfinite(value):
            raise ValueError("duration_ms must be a finite number")
        return value


class PipelineStepResult(BaseModel):
    """One deterministic step result, with its own provenance and limits."""

    model_config = ConfigDict(extra="forbid")

    step_id: str
    input: str
    operation: str
    output_columns: list[str]
    columns_used: list[str]
    group_by: list[str]
    date_grouping: DateGrouping | None
    filters_applied: list[AppliedFilter]
    #: Rows in this step's declared input: the stored dataset when ``input`` is
    #: ``"dataset"``, otherwise the bounded output of the referenced step.
    source_row_count: int = Field(ge=0)
    matched_row_count: int = Field(ge=0)
    result_row_count: int = Field(ge=0)
    rows: list[dict[str, Any]]
    execution: ExecutionMetadata
    evidence: list[str]
    limitations: list[str]

    @field_validator("rows")
    @classmethod
    def require_json_safe_rows(
        cls, rows: list[dict[str, Any]]
    ) -> list[dict[str, Any]]:
        for row in rows:
            for key, value in row.items():
                if not isinstance(key, str):
                    raise ValueError("row keys must be strings")
                if not _is_json_safe(value):
                    raise ValueError(
                        "row values must be JSON-safe scalars, not "
                        f"{type(value).__name__}"
                    )
        return rows

    @model_validator(mode="after")
    def check_row_count_invariants(self) -> PipelineStepResult:
        if self.result_row_count != len(self.rows):
            raise ValueError(
                "result_row_count must equal the number of returned rows"
            )
        if self.matched_row_count > self.source_row_count:
            raise ValueError(
                "matched_row_count cannot exceed source_row_count"
            )
        if self.result_row_count > self.execution.row_limit:
            raise ValueError(
                "result_row_count cannot exceed execution.row_limit"
            )
        if (
            self.operation in GROUPED_OPERATIONS
            and self.result_row_count > self.matched_row_count
        ):
            raise ValueError(
                "a grouped result cannot contain more rows than matched rows"
            )
        if (
            self.execution.truncated
            and self.result_row_count != self.execution.row_limit
        ):
            raise ValueError(
                "a truncated result must return exactly row_limit rows"
            )
        if set(self.output_columns) != {
            key for row in self.rows for key in row
        } and self.rows:
            raise ValueError("rows must use the declared output columns")
        return self


class AnalysisPipelineResult(BaseModel):
    """The complete deterministic outcome of one bounded pipeline."""

    model_config = ConfigDict(extra="forbid")

    dataset_id: str
    pipeline_version: int = Field(ge=1)
    final_step_id: str
    final_output_columns: list[str]
    steps: list[PipelineStepResult] = Field(
        min_length=1, max_length=MAX_PIPELINE_STEPS
    )
    #: Rows in the original stored dataset snapshot, independent of any
    #: intermediate step's row count.
    dataset_row_count: int = Field(ge=0)
    evidence: list[str]
    limitations: list[str]
    execution: PipelineExecutionMetadata

    @model_validator(mode="after")
    def check_pipeline_shape(self) -> AnalysisPipelineResult:
        step_ids = [step.step_id for step in self.steps]
        if len(set(step_ids)) != len(step_ids):
            raise ValueError("pipeline step ids must be unique")
        if self.final_step_id != step_ids[-1]:
            raise ValueError("final_step_id must identify the last step")
        if self.final_output_columns != self.steps[-1].output_columns:
            raise ValueError(
                "final_output_columns must match the final step output columns"
            )
        if self.execution.step_count != len(self.steps):
            raise ValueError("execution.step_count must match the steps")
        if self.execution.truncated != any(
            step.execution.truncated for step in self.steps
        ):
            raise ValueError(
                "pipeline truncation must reflect the step truncations"
            )
        return self

    def final_analysis_result(self, dataset_id: str) -> AnalysisResult:
        """Return the final step as a regular AnalysisResult for /ask."""

        last = self.steps[-1]
        return AnalysisResult(
            dataset_id=dataset_id,
            operation=last.operation,
            columns_used=list(last.columns_used),
            group_by=list(last.group_by),
            date_grouping=last.date_grouping,
            filters_applied=list(last.filters_applied),
            source_row_count=last.source_row_count,
            matched_row_count=last.matched_row_count,
            result_row_count=last.result_row_count,
            rows=[dict(row) for row in last.rows],
            execution=last.execution,
            evidence=[*self.evidence, *last.evidence],
            limitations=[*self.limitations, *last.limitations],
            input_source=last.input,
            dataset_row_count=self.dataset_row_count,
        )
