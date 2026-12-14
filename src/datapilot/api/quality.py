"""Project profiling output into the public dataset-quality contract.

This module is an adapter, not an engine. Every statistic it publishes is read
from :func:`datapilot.data.profiling.profile_dataset`; the only arithmetic added
here is trivial aggregation over numbers profiling already produced (totals and
percentages of the missing and duplicate counts).

Two bounds keep one response predictable: the correlation matrix covers at most
``MAX_CORRELATION_COLUMNS`` numeric columns, and the warning list at most
``MAX_WARNINGS`` entries. The correlation bound is passed into profiling so it
applies *before* the matrix is computed; both bounds are reported in the payload
when they apply, so a truncated response is never mistaken for a complete one.
"""

from __future__ import annotations

from typing import Any

from datapilot.schemas.datasets import (
    CategoricalStatistics,
    NumericStatistics,
    OutlierSummary,
)
from datapilot.schemas.quality import (
    ColumnQuality,
    CorrelationSummary,
    DatasetQualityResponse,
    DuplicateSummary,
    MissingSummary,
    QualityWarning,
)

#: Correlation is quadratic in the number of numeric columns, so the selection
#: is bounded before the matrix is computed. Twenty columns is 400 cells:
#: informative, still a small payload, and never a wasted calculation.
MAX_CORRELATION_COLUMNS = 20

#: Per-column notes could reach twice the column limit; the list stays bounded.
MAX_WARNINGS = 100


def _percentage(part: int, whole: int) -> float:
    """Percentage of ``whole``, defined as ``0.0`` for an empty denominator."""

    return part / whole * 100 if whole else 0.0


def _column_quality(column: dict[str, Any]) -> ColumnQuality:
    """Map one profiling column onto the public column shape."""

    numeric = column.get("numeric_statistics")
    categorical = column.get("categorical_statistics")
    outlier = column.get("outlier_summary")
    return ColumnQuality(
        name=str(column["name"]),
        data_type=str(column["data_type"]),
        missing_count=int(column["missing_count"]),
        missing_percentage=float(column["missing_percentage"]),
        numeric_statistics=NumericStatistics(**numeric) if numeric else None,
        categorical_statistics=(
            CategoricalStatistics(**categorical) if categorical else None
        ),
        outlier_summary=OutlierSummary(**outlier) if outlier else None,
    )


def _correlation(
    matrix: dict[str, dict[str, float | None]],
    numeric_columns_total: int,
) -> CorrelationSummary:
    """Describe the matrix profiling already bounded.

    Profiling truncates the numeric columns *before* computing the matrix, so
    ``truncated`` is decided from the number of numeric columns the dataset
    actually has, not from the rows this payload happens to contain.
    """

    names = list(matrix)
    return CorrelationSummary(
        # Profiling only builds a matrix when at least two numeric columns exist.
        available=len(names) >= 2,
        columns=names,
        matrix=matrix,
        truncated=numeric_columns_total > MAX_CORRELATION_COLUMNS,
    )


def _warnings(
    columns: list[ColumnQuality],
    correlation: CorrelationSummary,
    row_count: int,
) -> list[QualityWarning]:
    """Describe what the data is missing and what this report left out.

    Every note is a fact about the data or about a bound applied above. None is
    a score or a threshold judgement, and none repeats a cell value.
    """

    notes: list[QualityWarning] = []
    if not correlation.available:
        notes.append(
            QualityWarning(
                code="correlation_unavailable",
                message="Correlation needs at least two numeric columns.",
            )
        )
    if correlation.truncated:
        notes.append(
            QualityWarning(
                code="correlation_truncated",
                message=(
                    "Correlation is limited to the first "
                    f"{MAX_CORRELATION_COLUMNS} numeric columns."
                ),
            )
        )

    for column in columns:
        if row_count and column.missing_count >= row_count:
            notes.append(
                QualityWarning(
                    code="fully_missing_column",
                    column=column.name,
                    message=f"Column '{column.name}' contains no values.",
                )
            )
        statistics = column.numeric_statistics
        if (
            statistics is not None
            and statistics.min is not None
            and statistics.min == statistics.max
        ):
            notes.append(
                QualityWarning(
                    code="constant_numeric_column",
                    column=column.name,
                    message=f"Column '{column.name}' repeats a single value.",
                )
            )

    if len(notes) > MAX_WARNINGS:
        notes = notes[: MAX_WARNINGS - 1]
        notes.append(
            QualityWarning(
                code="warnings_truncated",
                message="Further warnings were omitted from this report.",
            )
        )
    return notes


def build_dataset_quality(
    dataset_id: str,
    profile: dict[str, Any],
    *,
    numeric_columns_total: int,
) -> DatasetQualityResponse:
    """Build the quality report for one already-profiled dataset.

    ``numeric_columns_total`` is the dataset's numeric column count before any
    correlation bound, so a truncated matrix can be reported as truncated.
    """

    row_count = int(profile["row_count"])
    column_count = int(profile["column_count"])
    columns = [_column_quality(column) for column in profile["columns"]]

    total_cells = row_count * column_count
    missing_cells = sum(column.missing_count for column in columns)
    columns_with_missing = sum(1 for column in columns if column.missing_count)
    duplicate_rows = int(profile["duplicate_row_count"])
    correlation = _correlation(
        profile.get("correlation_matrix") or {},
        numeric_columns_total,
    )

    return DatasetQualityResponse(
        dataset_id=dataset_id,
        row_count=row_count,
        column_count=column_count,
        missing=MissingSummary(
            total_cells=total_cells,
            missing_cells=missing_cells,
            missing_percentage=_percentage(missing_cells, total_cells),
            columns_with_missing=columns_with_missing,
            complete_columns=len(columns) - columns_with_missing,
        ),
        duplicates=DuplicateSummary(
            duplicate_rows=duplicate_rows,
            duplicate_percentage=_percentage(duplicate_rows, row_count),
        ),
        columns=columns,
        correlation=correlation,
        warnings=_warnings(columns, correlation, row_count),
    )


__all__ = [
    "MAX_CORRELATION_COLUMNS",
    "MAX_WARNINGS",
    "build_dataset_quality",
]
