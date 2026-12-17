"""Pure helpers for the generic deterministic Plan Builder.

This module only maps constrained widget choices into the backend's strict
``AnalysisPlan`` JSON shape. It never executes SQL, never recomputes data, and
never invents a column or operator the backend does not support. The backend
performs the final dataset-aware validation.
"""

from __future__ import annotations

import math
from typing import Any

from frontend.api_client import DatasetSchema

#: A compact, practical subset of the full analysis vocabulary.
SINGLE_OPERATIONS: tuple[str, ...] = (
    "count_rows",
    "count_distinct",
    "sum",
    "average",
    "median",
    "min",
    "max",
    "missing_values",
)
GROUPED_OPERATIONS: tuple[str, ...] = ("group_by", "top_n")
OPERATIONS: tuple[str, ...] = (*SINGLE_OPERATIONS, *GROUPED_OPERATIONS)
COLUMN_REQUIRED_OPERATIONS = frozenset(
    {"count_distinct", "sum", "average", "median", "min", "max"}
)
NUMERIC_AGGREGATES = frozenset({"sum", "average", "median"})
ORDERED_AGGREGATES = frozenset({"min", "max"})
AGGREGATION_FUNCTIONS: tuple[str, ...] = (
    "count",
    "count_distinct",
    "sum",
    "average",
    "median",
    "min",
    "max",
)
DATE_GRANULARITIES: tuple[str, ...] = ("day", "week", "month", "quarter", "year")
NULL_OPERATORS = frozenset({"is_null", "is_not_null"})

FILTER_OPERATORS: dict[str, tuple[str, ...]] = {
    "numeric": ("eq", "ne", "gt", "gte", "lt", "lte", "is_null", "is_not_null"),
    "datetime": ("eq", "ne", "gt", "gte", "lt", "lte", "is_null", "is_not_null"),
    "boolean": ("eq", "ne", "is_null", "is_not_null"),
    "string": ("eq", "ne", "contains", "starts_with", "is_null", "is_not_null"),
}


class PlanBuilderError(ValueError):
    """A widget selection cannot form a valid AnalysisPlan."""


def columns_for_aggregation(schema: DatasetSchema, function: str) -> tuple[str, ...]:
    """Return columns that can feed ``function``, in schema order."""

    if function == "count":
        return ()
    kinds = schema.kinds
    if function == "count_distinct":
        return tuple(column.name for column in schema.columns)
    if function in NUMERIC_AGGREGATES:
        return tuple(
            column.name for column in schema.columns if kinds.get(column.name) == "numeric"
        )
    if function in ORDERED_AGGREGATES:
        return tuple(
            column.name
            for column in schema.columns
            if kinds.get(column.name) in {"numeric", "datetime"}
        )
    raise PlanBuilderError(f"Unsupported aggregation '{function}'.")


def date_columns(schema: DatasetSchema) -> tuple[str, ...]:
    """Return datetime columns usable for date grouping."""

    kinds = schema.kinds
    return tuple(
        column.name
        for column in schema.columns
        if kinds.get(column.name) == "datetime"
    )


def _kind(schema: DatasetSchema, column: str | None, *, where: str) -> str:
    if not isinstance(column, str) or not column:
        raise PlanBuilderError(f"Choose a column for {where}.")
    kind = schema.kinds.get(column)
    if kind is None:
        raise PlanBuilderError(f"Column '{column}' is not in this dataset.")
    return kind


def _check_column_kind(
    schema: DatasetSchema,
    column: str,
    allowed: set[str] | frozenset[str],
) -> None:
    kind = _kind(schema, column, where="this operation")
    if kind not in allowed:
        raise PlanBuilderError(
            f"Column '{column}' is {kind}, but this operation needs "
            f"{', '.join(sorted(allowed))}."
        )


def _filter_payload(
    schema: DatasetSchema,
    column: str | None,
    operator: str | None,
    value: Any,
) -> dict[str, Any] | None:
    if column is None and operator is None:
        return None
    if not isinstance(column, str) or not isinstance(operator, str):
        raise PlanBuilderError("Choose both a filter column and a comparison.")
    kind = _kind(schema, column, where="the filter")
    if operator not in FILTER_OPERATORS.get(kind, ()):
        raise PlanBuilderError(f"Comparison '{operator}' is not valid for {kind} columns.")
    if operator in NULL_OPERATORS:
        return {"column": column, "operator": operator}
    if value is None:
        raise PlanBuilderError("Choose a filter value.")
    if kind == "numeric" and (isinstance(value, bool) or not isinstance(value, (int, float))):
        raise PlanBuilderError("A numeric filter needs a number.")
    if kind == "numeric" and isinstance(value, float) and not math.isfinite(value):
        raise PlanBuilderError("A numeric filter needs a finite number.")
    if kind == "datetime" and not isinstance(value, str):
        raise PlanBuilderError("A date filter needs an ISO date string.")
    if kind == "boolean" and not isinstance(value, bool):
        raise PlanBuilderError("A boolean filter needs True or False.")
    if kind == "string" and not isinstance(value, str):
        raise PlanBuilderError("A text filter needs text.")
    return {"column": column, "operator": operator, "value": value}


def build_plan(
    schema: DatasetSchema,
    *,
    operation: str,
    column: str | None = None,
    group_column: str | None = None,
    date_column: str | None = None,
    date_granularity: str | None = None,
    aggregation: str | None = None,
    aggregation_column: str | None = None,
    limit: int = 10,
    filter_column: str | None = None,
    filter_operator: str | None = None,
    filter_value: Any = None,
) -> dict[str, Any]:
    """Build one strict AnalysisPlan payload from constrained choices."""

    if operation not in OPERATIONS:
        raise PlanBuilderError(f"Operation '{operation}' is not available.")

    plan: dict[str, Any] = {"operation": operation}

    if operation in COLUMN_REQUIRED_OPERATIONS:
        allowed = (
            {"numeric", "datetime"}
            if operation in ORDERED_AGGREGATES
            else {"numeric"}
            if operation in NUMERIC_AGGREGATES
            else {"numeric", "datetime", "boolean", "string"}
        )
        if column is None:
            raise PlanBuilderError("No column is available for this operation.")
        _check_column_kind(schema, column, allowed)
        plan["column"] = column
    elif operation == "missing_values" and column:
        _kind(schema, column, where="the missing-value analysis")
        plan["column"] = column

    if operation in GROUPED_OPERATIONS:
        if aggregation not in AGGREGATION_FUNCTIONS:
            raise PlanBuilderError("Choose an aggregation.")
        if bool(group_column) == bool(date_column):
            raise PlanBuilderError("Choose either one group column or one date bucket.")
        if group_column:
            _kind(schema, group_column, where="grouping")
            plan["group_by"] = [group_column]
        else:
            if date_column is None:
                raise PlanBuilderError("No date column is available for grouping.")
            if _kind(schema, date_column, where="date grouping") != "datetime":
                raise PlanBuilderError("Date grouping needs a date column.")
            if date_granularity not in DATE_GRANULARITIES:
                raise PlanBuilderError("Choose a date granularity.")
            plan["date_grouping"] = {
                "column": date_column,
                "granularity": date_granularity,
            }
        aggregate: dict[str, Any] = {"function": aggregation}
        if aggregation == "count":
            aggregate["column"] = None
        else:
            if aggregation_column is None:
                raise PlanBuilderError("No column is available for this aggregation.")
            _check_column_kind(
                schema,
                aggregation_column,
                {"numeric", "datetime", "boolean", "string"}
                if aggregation == "count_distinct"
                else {"numeric", "datetime"}
                if aggregation in ORDERED_AGGREGATES
                else {"numeric"},
            )
            aggregate["column"] = aggregation_column
        plan["aggregations"] = [aggregate]
        if isinstance(limit, bool) or not isinstance(limit, int) or not 1 <= limit <= 1000:
            raise PlanBuilderError("Limit must be a whole number from 1 to 1000.")
        plan["limit"] = limit

    applied_filter = _filter_payload(schema, filter_column, filter_operator, filter_value)
    if applied_filter is not None:
        plan["filters"] = [applied_filter]
    return plan


__all__ = [
    "AGGREGATION_FUNCTIONS",
    "COLUMN_REQUIRED_OPERATIONS",
    "DATE_GRANULARITIES",
    "FILTER_OPERATORS",
    "GROUPED_OPERATIONS",
    "NULL_OPERATORS",
    "OPERATIONS",
    "SINGLE_OPERATIONS",
    "PlanBuilderError",
    "build_plan",
    "columns_for_aggregation",
    "date_columns",
]
