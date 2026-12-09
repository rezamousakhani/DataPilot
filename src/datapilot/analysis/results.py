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

from datapilot.analysis.plan import GROUPED_OPERATIONS, MAX_RESULT_ROWS, DateGrouping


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
