"""Strict response models for the dataset quality endpoint.

Quality is a *projection* of the profiling output, not a second profiling
engine: every number here is already computed by
:func:`datapilot.data.profiling.profile_dataset`. This module only fixes the
public shape, so a client can depend on it while the profiling internals stay
free to change.

The contract is deliberately aggregate-only. It carries counts, percentages and
summary statistics, never a dataset row, a cell value, or a storage path.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict

from datapilot.schemas.datasets import (
    CategoricalStatistics,
    NumericStatistics,
    OutlierSummary,
)


class MissingSummary(BaseModel):
    """Missing cells across the whole dataset, derived from per-column counts."""

    model_config = ConfigDict(extra="forbid")

    total_cells: int
    missing_cells: int
    missing_percentage: float
    columns_with_missing: int
    complete_columns: int


class DuplicateSummary(BaseModel):
    """Rows that repeat an earlier row across every column."""

    model_config = ConfigDict(extra="forbid")

    duplicate_rows: int
    duplicate_percentage: float


class ColumnQuality(BaseModel):
    """One column's quality facts, exactly as profiling reports them."""

    model_config = ConfigDict(extra="forbid")

    name: str
    data_type: str
    missing_count: int
    missing_percentage: float
    numeric_statistics: NumericStatistics | None
    categorical_statistics: CategoricalStatistics | None
    outlier_summary: OutlierSummary | None


class CorrelationSummary(BaseModel):
    """A bounded correlation matrix over the numeric columns."""

    model_config = ConfigDict(extra="forbid")

    available: bool
    columns: list[str]
    matrix: dict[str, dict[str, float | None]]
    truncated: bool


#: Reasons a quality report may carry. Each is a fact about the data or about
#: a bound this endpoint applied, never a heuristic score.
QualityWarningCode = Literal[
    "correlation_unavailable",
    "correlation_truncated",
    "fully_missing_column",
    "constant_numeric_column",
    "warnings_truncated",
]


class QualityWarning(BaseModel):
    """One bounded, client-renderable note about the dataset."""

    model_config = ConfigDict(extra="forbid")

    code: QualityWarningCode
    message: str
    column: str | None = None


class DatasetQualityResponse(BaseModel):
    """The complete quality report for one stored dataset."""

    model_config = ConfigDict(extra="forbid")

    dataset_id: str
    row_count: int
    column_count: int
    missing: MissingSummary
    duplicates: DuplicateSummary
    columns: list[ColumnQuality]
    correlation: CorrelationSummary
    warnings: list[QualityWarning]


__all__ = [
    "ColumnQuality",
    "CorrelationSummary",
    "DatasetQualityResponse",
    "DuplicateSummary",
    "MissingSummary",
    "QualityWarning",
    "QualityWarningCode",
]
