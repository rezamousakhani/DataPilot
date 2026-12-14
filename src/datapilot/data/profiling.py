"""Deterministic data profiling using Pandas calculations."""

import math
import re
from dataclasses import dataclass
from typing import Any, Literal

import pandas as pd
from pandas.api.types import (
    is_bool_dtype,
    is_datetime64_any_dtype,
    is_float_dtype,
    is_integer_dtype,
    is_numeric_dtype,
)

from datapilot.data.ingestion import json_safe_value

_DATE_NAME = re.compile(r"date|time|day|month|year", re.IGNORECASE)
_DATE_SHAPE = re.compile(r"[-/:T]")
_DATE_SAMPLE_SIZE = 1_000

ColumnKind = Literal["numeric", "datetime", "boolean", "string"]


@dataclass(frozen=True, slots=True)
class ColumnInfo:
    """One dataset column as downstream analysis code sees it."""

    name: str
    kind: ColumnKind
    dtype: str


def classify_column(series: pd.Series, name: str) -> ColumnKind:
    """Map a Pandas dtype plus date heuristics onto a coarse analysis kind."""

    dtype = series.dtype
    if is_bool_dtype(dtype):
        return "boolean"
    if is_integer_dtype(dtype) or is_float_dtype(dtype):
        return "numeric"
    if is_datetime64_any_dtype(dtype):
        return "datetime"
    if detect_date_column(series, name):
        return "datetime"
    return "string"


def describe_columns(frame: pd.DataFrame) -> tuple[ColumnInfo, ...]:
    """Return the ordered column allowlist used by analysis validation."""

    return tuple(
        ColumnInfo(
            name=str(name),
            kind=classify_column(frame[name], str(name)),
            dtype=str(frame[name].dtype),
        )
        for name in frame.columns
    )


def detect_date_column(series: pd.Series, name: str) -> bool:
    """Detect dates only when most sampled nonmissing text values parse reliably.

    Detection is bounded to a sample so that classifying a wide text dataset
    costs a predictable amount of CPU instead of re-parsing every cell.
    """

    if is_datetime64_any_dtype(series.dtype):
        return True
    if is_numeric_dtype(series.dtype):
        return False
    values = series.dropna().astype("string")
    if values.empty:
        return False
    sample = values.head(_DATE_SAMPLE_SIZE)
    if not _DATE_NAME.search(name) and not any(_DATE_SHAPE.search(value) for value in sample):
        return False
    parsed = pd.to_datetime(sample, errors="coerce", format="mixed")
    return int(parsed.notna().sum()) / len(sample) >= 0.8


def detect_data_type(series: pd.Series, name: str) -> str:
    """Return a stable, human-readable inferred column type."""

    dtype = series.dtype
    if is_bool_dtype(dtype):
        return "boolean"
    if is_integer_dtype(dtype):
        return "integer"
    if is_float_dtype(dtype):
        return "number"
    if is_datetime64_any_dtype(dtype) or detect_date_column(series, name):
        return "datetime"
    return "string"


def _number(value: Any) -> float | int | None:
    result = json_safe_value(value)
    if result is None or isinstance(result, bool):
        return None
    if isinstance(result, (int, float)):
        if isinstance(result, float) and not math.isfinite(result):
            return None
        return result
    return None


def _categorical_statistics(series: pd.Series) -> dict[str, Any]:
    counts = series.value_counts(dropna=True, sort=False)
    frequent = [
        {"value": json_safe_value(value), "count": int(count)}
        for value, count in counts.items()
    ]
    frequent.sort(
        key=lambda item: (
            -item["count"],
            type(item["value"]).__name__,
            repr(item["value"]),
        )
    )
    return {
        "unique_count": int(series.nunique(dropna=True)),
        "most_frequent_values": frequent[:5],
    }


def select_numeric_columns(
    frame: pd.DataFrame,
    limit: int | None = None,
) -> pd.DataFrame:
    """Return the numeric columns considered for correlation, in dataset order.

    ``limit`` is applied to the selection *before* any matrix is computed, so a
    wide dataset never pays for a quadratic calculation whose result would then
    be discarded. Selection follows the frame's own column order, so the same
    frame always yields the same columns.

    A ``limit`` below two leaves no pair to correlate; the caller then reports
    no matrix rather than an empty one.
    """

    numeric = frame.select_dtypes(include="number")
    if limit is None:
        return numeric
    return numeric.iloc[:, :limit]


def profile_dataset(
    frame: pd.DataFrame,
    *,
    max_correlation_columns: int | None = None,
) -> dict[str, Any]:
    """Calculate dataset, column, duplicate, outlier, and correlation summaries.

    ``max_correlation_columns`` bounds the correlation *computation*, not just
    its output: the numeric columns are truncated before ``corr`` runs. Omitting
    it keeps the historical behaviour of correlating every numeric column.
    """

    row_count, column_count = frame.shape
    columns: list[dict[str, Any]] = []
    for name in frame.columns:
        series = frame[name]
        missing_count = int(series.isna().sum())
        data_type = detect_data_type(series, str(name))
        column: dict[str, Any] = {
            "name": str(name),
            "data_type": data_type,
            "missing_count": missing_count,
            "missing_percentage": (
                missing_count / row_count * 100 if row_count else 0.0
            ),
            "date_detected": data_type == "datetime",
            "numeric_statistics": None,
            "categorical_statistics": None,
            "outlier_summary": None,
        }
        if is_numeric_dtype(series.dtype) and not is_bool_dtype(series.dtype):
            values = series.dropna()
            if not values.empty:
                lower_quartile = values.quantile(0.25)
                upper_quartile = values.quantile(0.75)
                spread = upper_quartile - lower_quartile
                lower_bound = lower_quartile - 1.5 * spread
                upper_bound = upper_quartile + 1.5 * spread
                column["numeric_statistics"] = {
                    "min": _number(values.min()),
                    "max": _number(values.max()),
                    "mean": _number(values.mean()),
                    "median": _number(values.median()),
                    "standard_deviation": _number(values.std()),
                }
                column["outlier_summary"] = {
                    "count": int(((values < lower_bound) | (values > upper_bound)).sum()),
                    "lower_bound": _number(lower_bound),
                    "upper_bound": _number(upper_bound),
                }
        elif data_type != "datetime":
            column["categorical_statistics"] = _categorical_statistics(series)
        columns.append(column)

    numeric = select_numeric_columns(frame, max_correlation_columns)
    correlation: dict[str, dict[str, float | None]] = {}
    if numeric.shape[1] >= 2:
        matrix = numeric.corr()
        for row_name in matrix.index:
            correlation[str(row_name)] = {
                str(column_name): _number(matrix.loc[row_name, column_name])
                for column_name in matrix.columns
            }

    return {
        "row_count": row_count,
        "column_count": column_count,
        "duplicate_row_count": int(frame.duplicated().sum()),
        "columns": columns,
        "correlation_matrix": correlation,
    }
