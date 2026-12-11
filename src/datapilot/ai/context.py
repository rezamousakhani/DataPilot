"""Minimal, privacy-preserving dataset context for AI planning.

The builder accepts the existing profiling output and the existing column
classification, then projects only an explicit allowlist of fields. It never
serializes the profile wholesale, never includes cell values, and never
mutates its inputs.

This module must stay independent of FastAPI, Streamlit, HTTP clients,
providers, DuckDB, analysis execution, and dataset storage.
"""

from __future__ import annotations

import json
import math
import unicodedata
from collections.abc import Mapping, Sequence
from typing import Any

from datapilot.data.profiling import ColumnInfo

_ALLOWED_KINDS = frozenset({"numeric", "datetime", "boolean", "string"})
_MAX_COLUMN_NAME_CHARS = 128
_MAX_DTYPE_CHARS = 64
_SIGNIFICANT_DIGITS = 4


def serialize_context(context: Mapping[str, Any]) -> str:
    """Serialize a context deterministically for byte accounting and transport."""

    serialized = json.dumps(
        context,
        ensure_ascii=False,
        separators=(",", ":"),
        allow_nan=False,
    )
    # JSON can represent lone surrogates but UTF-8 cannot. Escape only those
    # code units in the JSON text; decoding still recovers the exact coordinate.
    return "".join(
        f"\\u{ord(character):04x}"
        if 0xD800 <= ord(character) <= 0xDFFF
        else character
        for character in serialized
    )


def context_size_bytes(context: Mapping[str, Any]) -> int:
    """Return the UTF-8 byte length of the serialized context."""

    return len(serialize_context(context).encode("utf-8"))


def build_dataset_context(
    profile: Mapping[str, Any],
    columns: Sequence[ColumnInfo],
    *,
    max_bytes: int,
    min_rows_for_numeric_stats: int,
) -> dict[str, Any]:
    """Build the allowlisted planning context, degrading to fit ``max_bytes``.

    ``profile`` is the output of :func:`datapilot.data.profiling.profile_dataset`
    and ``columns`` the output of ``describe_columns`` for the same frame.
    """

    if not isinstance(max_bytes, int) or isinstance(max_bytes, bool) or max_bytes <= 0:
        raise ValueError("max_bytes must be a positive integer")
    if (
        not isinstance(min_rows_for_numeric_stats, int)
        or isinstance(min_rows_for_numeric_stats, bool)
        or min_rows_for_numeric_stats <= 0
    ):
        raise ValueError("min_rows_for_numeric_stats must be a positive integer")
    if not isinstance(profile, Mapping):
        raise ValueError("dataset profile is invalid")
    if not isinstance(columns, Sequence) or isinstance(
        columns, (str, bytes, bytearray)
    ):
        raise ValueError("dataset column metadata is invalid")

    row_count = _require_non_negative_int(profile.get("row_count"))
    column_count = _require_non_negative_int(profile.get("column_count"))

    profile_columns = profile.get("columns")
    if not isinstance(profile_columns, Sequence) or isinstance(
        profile_columns, (str, bytes, bytearray)
    ):
        raise ValueError("dataset profile is invalid")
    if len(profile_columns) != column_count or len(columns) != column_count:
        raise ValueError("dataset column metadata is inconsistent")

    by_name: dict[str, Mapping[str, Any]] = {}
    for entry in profile_columns:
        if not isinstance(entry, Mapping):
            raise ValueError("dataset column metadata is invalid")
        raw_name = entry.get("name")
        if not isinstance(raw_name, str) or not raw_name:
            raise ValueError("dataset column metadata is invalid")
        if raw_name in by_name:
            raise ValueError("dataset column metadata is ambiguous")
        by_name[raw_name] = entry

    validated: list[tuple[str, str, str]] = []
    for column in columns:
        validated.append(_validate_column(column))

    supplied_names = [name for name, _kind, _dtype in validated]
    if len(set(supplied_names)) != len(supplied_names):
        raise ValueError("dataset column metadata is ambiguous")
    if set(supplied_names) != set(by_name):
        raise ValueError("dataset column metadata is inconsistent")

    payload: list[dict[str, Any]] = []
    for name, kind, dtype in validated:
        entry = by_name[name]

        column_payload: dict[str, Any] = {
            "name": name,
            "kind": kind,
            "dtype": dtype,
            "missing_percentage": _missing_percentage(entry),
        }

        distinct_count = _distinct_count(entry)
        if distinct_count is not None:
            column_payload["distinct_count"] = distinct_count

        if kind == "numeric" and row_count >= min_rows_for_numeric_stats:
            numeric = entry.get("numeric_statistics")
            if isinstance(numeric, Mapping):
                mean = _finite_number(numeric.get("mean"))
                if mean is not None:
                    column_payload["mean"] = _round_significant(mean)
                deviation = _finite_number(numeric.get("standard_deviation"))
                if deviation is not None:
                    column_payload["std"] = _round_significant(deviation)

        payload.append(column_payload)

    return _fit_to_limit(
        payload,
        row_count=row_count,
        column_count=column_count,
        max_bytes=max_bytes,
    )


def _fit_to_limit(
    payload: list[dict[str, Any]],
    *,
    row_count: int,
    column_count: int,
    max_bytes: int,
) -> dict[str, Any]:
    """Degrade statistics, then distinct counts, then columns, until it fits."""

    full = _assemble(payload, row_count, column_count, False, False)
    if context_size_bytes(full) <= max_bytes:
        return full

    had_statistics = any(
        "mean" in column or "std" in column for column in payload
    )
    without_stats = [
        {key: value for key, value in column.items() if key not in {"mean", "std"}}
        for column in payload
    ]
    candidate = _assemble(
        without_stats,
        row_count,
        column_count,
        had_statistics,
        False,
    )
    if context_size_bytes(candidate) <= max_bytes:
        return candidate

    had_distinct = any("distinct_count" in column for column in without_stats)
    statistics_truncated = had_statistics or had_distinct
    without_distinct = [
        {
            key: value
            for key, value in column.items()
            if key != "distinct_count"
        }
        for column in without_stats
    ]
    candidate = _assemble(
        without_distinct,
        row_count,
        column_count,
        statistics_truncated,
        False,
    )
    if context_size_bytes(candidate) <= max_bytes:
        return candidate

    for count in range(len(without_distinct) - 1, -1, -1):
        candidate = _assemble(
            without_distinct[:count],
            row_count,
            column_count,
            statistics_truncated,
            True,
        )
        if context_size_bytes(candidate) <= max_bytes:
            return candidate

    raise ValueError(
        "The dataset context cannot fit within the configured size limit."
    )


def _assemble(
    columns: list[dict[str, Any]],
    row_count: int,
    column_count: int,
    statistics_truncated: bool,
    columns_truncated: bool,
) -> dict[str, Any]:
    return {
        "dataset": {
            "row_count": row_count,
            "column_count": column_count,
        },
        "columns": columns,
        "statistics_truncated": statistics_truncated,
        "columns_truncated": columns_truncated,
    }


def _validate_column(column: ColumnInfo) -> tuple[str, str, str]:
    name = getattr(column, "name", None)
    kind = getattr(column, "kind", None)
    dtype = getattr(column, "dtype", None)

    if (
        not isinstance(name, str)
        or not name
        or len(name) > _MAX_COLUMN_NAME_CHARS
        or any(unicodedata.category(character) == "Cc" for character in name)
    ):
        raise ValueError("dataset column name is invalid")
    if not isinstance(kind, str) or kind not in _ALLOWED_KINDS:
        raise ValueError("dataset column kind is invalid")
    if not isinstance(dtype, str) or not dtype:
        raise ValueError("dataset column dtype is invalid")
    return name, kind, dtype[:_MAX_DTYPE_CHARS]


def _require_non_negative_int(value: object) -> int:
    if not isinstance(value, int) or isinstance(value, bool) or value < 0:
        raise ValueError("dataset metadata is invalid")
    return value


def _missing_percentage(entry: Mapping[str, Any]) -> float:
    value = entry.get("missing_percentage")
    number = _finite_number(value)
    if number is None or not 0.0 <= number <= 100.0:
        raise ValueError("dataset column metadata is invalid")
    return float(round(number, 1))


def _distinct_count(entry: Mapping[str, Any]) -> int | None:
    categorical = entry.get("categorical_statistics")
    if not isinstance(categorical, Mapping):
        return None
    unique = categorical.get("unique_count")
    if isinstance(unique, int) and not isinstance(unique, bool) and unique >= 0:
        return unique
    return None


def _finite_number(value: object) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    try:
        number = float(value)
    except (OverflowError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _round_significant(value: float) -> float:
    if value == 0.0:
        return 0.0
    return float(f"{value:.{_SIGNIFICANT_DIGITS}g}")
