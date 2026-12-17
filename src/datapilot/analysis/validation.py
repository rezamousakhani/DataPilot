"""Plan validation against a concrete dataset allowlist.

Shape validation lives in :mod:`datapilot.analysis.plan`. This module answers
the second question: *does this plan make sense for this dataset?*

Everything here is an allowlist. A column is usable only if its exact name is
present in the dataset, an operator is usable only if the column kind gives it
clearly defined semantics, and a value is usable only if it matches the column
kind exactly. Nothing is inferred, coerced silently, or passed through to SQL.

Date contract
-------------
Date filter values must be naive ISO-8601:

* ``YYYY-MM-DD``
* ``YYYY-MM-DDTHH:MM``
* ``YYYY-MM-DDTHH:MM:SS``
* ``YYYY-MM-DDTHH:MM:SS.ffffff``

Timezone offsets, month-only strings, locale formats and natural language are
rejected. Dataset timestamps are stored without a timezone, so accepting an
offset would silently shift the comparison.
"""

from __future__ import annotations

import re
from datetime import datetime
from typing import Sequence

from datapilot.analysis.plan import (
    COLUMN_REQUIRED_OPERATIONS,
    GROUPED_OPERATIONS,
    MAX_SAFE_FILTER_INTEGER,
    AnalysisPlan,
    Filter,
    is_finite_number,
    is_supported_integer,
    output_column_names,
    scalar_kind,
)
from datapilot.core.errors import InvalidAnalysisPlanError
from datapilot.data.profiling import ColumnInfo, ColumnKind, describe_columns

__all__ = [
    "ColumnInfo",
    "ColumnKind",
    "NUMERIC_AGGREGATES",
    "ORDERED_AGGREGATES",
    "describe_columns",
    "output_columns_for_plan",
    "parse_iso_datetime",
    "validate_plan",
]

#: Aggregates that require a numeric input column.
NUMERIC_AGGREGATES = frozenset(
    {"sum", "average", "median", "stddev", "variance", "percentile"}
)
#: Aggregates that accept numeric or date input.
ORDERED_AGGREGATES = frozenset({"min", "max"})

_ISO_DATETIME_PATTERN = re.compile(
    r"^\d{4}-\d{2}-\d{2}(?:T\d{2}:\d{2}(?::\d{2}(?:\.\d{1,6})?)?)?$"
)

_NULL_OPERATORS = frozenset({"is_null", "is_not_null"})
_COMPARISON_OPERATORS = frozenset({"eq", "ne", "gt", "gte", "lt", "lte"})
_LIST_OPERATORS = frozenset({"in", "not_in"})
_TEXT_OPERATORS = frozenset({"contains", "starts_with"})

#: Operator/kind compatibility matrix. A kind not listed here has no operators.
#: Ordering operators are intentionally absent for boolean and text columns:
#: comparing booleans with ``>`` has no meaning, and text ordering depends on
#: collation, which is not a business question this engine should answer
#: implicitly.
_ALLOWED_OPERATORS: dict[str, frozenset[str]] = {
    "numeric": _NULL_OPERATORS
    | _COMPARISON_OPERATORS
    | _LIST_OPERATORS
    | frozenset({"between"}),
    "datetime": _NULL_OPERATORS
    | _COMPARISON_OPERATORS
    | _LIST_OPERATORS
    | frozenset({"between"}),
    "boolean": _NULL_OPERATORS | frozenset({"eq", "ne"}) | _LIST_OPERATORS,
    "string": _NULL_OPERATORS
    | frozenset({"eq", "ne"})
    | _LIST_OPERATORS
    | _TEXT_OPERATORS,
}


def parse_iso_datetime(value: object) -> datetime:
    """Parse a naive ISO-8601 date or datetime, rejecting anything else.

    This is the single date parser used by both validation and compilation, so
    the two can never disagree about what a valid date value is.
    """

    if not isinstance(value, str) or not _ISO_DATETIME_PATTERN.match(value):
        raise InvalidAnalysisPlanError(
            "Date filters require a naive ISO-8601 value of the form "
            "YYYY-MM-DD or YYYY-MM-DDTHH:MM[:SS[.ffffff]]."
        )
    try:
        return datetime.fromisoformat(value)
    except ValueError:
        raise InvalidAnalysisPlanError(
            "The supplied date value is not a valid calendar date."
        ) from None


def _lookup(columns: Sequence[ColumnInfo]) -> dict[str, ColumnInfo]:
    return {column.name: column for column in columns}


def _require(
    lookup: dict[str, ColumnInfo],
    name: str,
    *,
    where: str,
) -> ColumnInfo:
    try:
        return lookup[name]
    except KeyError:
        raise InvalidAnalysisPlanError(
            f"Column '{name}' referenced by {where} does not exist in this dataset."
        ) from None


def _require_kind(
    column: ColumnInfo,
    allowed: frozenset[str] | set[str],
    *,
    where: str,
) -> None:
    if column.kind not in allowed:
        expected = ", ".join(sorted(allowed))
        raise InvalidAnalysisPlanError(
            f"Column '{column.name}' is {column.kind} but {where} requires "
            f"{expected}."
        )


def validate_plan(plan: AnalysisPlan, columns: Sequence[ColumnInfo]) -> None:
    """Raise :class:`InvalidAnalysisPlanError` if the plan cannot be executed."""

    lookup = _lookup(columns)
    if not lookup:
        raise InvalidAnalysisPlanError("The dataset has no columns to analyze.")

    names = output_column_names(plan)
    if len(set(names)) != len(names):
        raise InvalidAnalysisPlanError(
            "The analysis would produce duplicate result column names."
        )

    _validate_metric_columns(plan, lookup)

    if plan.operation in GROUPED_OPERATIONS:
        _validate_grouping(plan, lookup)
    if plan.operation == "missing_values" and plan.column is not None:
        _require(lookup, plan.column, where="the missing-value analysis")

    _validate_filters(plan, lookup)

    if plan.sort:
        allowed_outputs = set(names)
        for spec in plan.sort:
            if spec.column not in allowed_outputs:
                raise InvalidAnalysisPlanError(
                    f"Sort column '{spec.column}' is not one of the result "
                    f"columns ({', '.join(names)})."
                )


def _validate_metric_columns(plan: AnalysisPlan, lookup: dict[str, ColumnInfo]) -> None:
    if plan.operation == "correlation":
        if plan.column is None or plan.second_column is None:
            raise InvalidAnalysisPlanError(
                "operation 'correlation' requires two numeric columns."
            )
        first = _require(
            lookup, plan.column, where="operation 'correlation'"
        )
        second = _require(
            lookup, plan.second_column, where="operation 'correlation'"
        )
        _require_kind(first, {"numeric"}, where="operation 'correlation'")
        _require_kind(second, {"numeric"}, where="operation 'correlation'")
        if first.name == second.name:
            raise InvalidAnalysisPlanError(
                "operation 'correlation' requires two different columns."
            )
    elif plan.operation in COLUMN_REQUIRED_OPERATIONS and plan.column is not None:
        column = _require(lookup, plan.column, where=f"operation '{plan.operation}'")
        _validate_aggregate_kind(
            column, plan.operation, where=f"operation '{plan.operation}'"
        )

    if plan.operation not in GROUPED_OPERATIONS:
        return

    for aggregation in plan.aggregations:
        if aggregation.column is None:
            continue
        column = _require(
            lookup,
            aggregation.column,
            where=f"aggregation '{aggregation.function}'",
        )
        _validate_aggregate_kind(
            column,
            aggregation.function,
            where=f"aggregation '{aggregation.function}'",
        )


def _validate_aggregate_kind(column: ColumnInfo, function: str, *, where: str) -> None:
    if function in NUMERIC_AGGREGATES:
        _require_kind(column, {"numeric"}, where=where)
    elif function in ORDERED_AGGREGATES:
        _require_kind(column, {"numeric", "datetime"}, where=where)
    elif function == "count_distinct":
        _require_kind(column, {"numeric", "datetime", "boolean", "string"}, where=where)
    # COUNT(*) and COUNT(column) accept every kind.


def _validate_grouping(plan: AnalysisPlan, lookup: dict[str, ColumnInfo]) -> None:
    for name in plan.group_by:
        _require(lookup, name, where="group_by")
    if plan.date_grouping is not None:
        column = _require(
            lookup,
            plan.date_grouping.column,
            where="date_grouping",
        )
        _require_kind(column, {"datetime"}, where="date_grouping")


def _validate_filters(plan: AnalysisPlan, lookup: dict[str, ColumnInfo]) -> None:
    for position, condition in enumerate(plan.filters):
        column = _require(
            lookup,
            condition.column,
            where=f"filter {position + 1}",
        )
        _validate_filter(column, condition)


def _validate_filter(column: ColumnInfo, condition: Filter) -> None:
    operator = condition.operator

    allowed = _ALLOWED_OPERATORS[column.kind]
    if operator not in allowed:
        raise InvalidAnalysisPlanError(
            f"Operator '{operator}' has no defined meaning for {column.kind} "
            f"column '{column.name}'."
        )

    if operator in _NULL_OPERATORS:
        return

    if operator in _TEXT_OPERATORS:
        return

    if operator in _LIST_OPERATORS:
        for value in condition.value:
            _validate_filter_value(column, value)
        return

    if operator == "between":
        low, high = condition.value
        _validate_filter_value(column, low)
        _validate_filter_value(column, high)
        _validate_between_order(column, low, high)
        return

    _validate_filter_value(column, condition.value)


def _validate_between_order(column: ColumnInfo, low, high) -> None:
    if column.kind == "numeric":
        if low > high:
            raise InvalidAnalysisPlanError(
                f"'between' on numeric column '{column.name}' requires the "
                "lower bound to be less than or equal to the upper bound."
            )
        return

    if column.kind == "datetime":
        if parse_iso_datetime(low) > parse_iso_datetime(high):
            raise InvalidAnalysisPlanError(
                f"'between' on date column '{column.name}' requires the earlier "
                "bound to come first."
            )


def _validate_filter_value(column: ColumnInfo, value) -> None:
    """Check that a single value matches the column kind exactly."""

    kind = scalar_kind(value)

    if column.kind == "numeric":
        if kind != "number":
            raise InvalidAnalysisPlanError(
                f"Column '{column.name}' is numeric but the filter compares it "
                f"with a {kind} value."
            )
        if not is_finite_number(value):
            raise InvalidAnalysisPlanError(
                f"Column '{column.name}' is numeric but the filter compares it "
                "with a non-finite value."
            )
        if isinstance(value, int) and not is_supported_integer(value):
            # Beyond 2**53 an integer can collapse onto a different value when
            # compared with a DOUBLE column. Reject before SQL is compiled.
            raise InvalidAnalysisPlanError(
                f"Column '{column.name}' is numeric but the filter compares it "
                f"with an integer outside the supported range "
                f"(+/- {MAX_SAFE_FILTER_INTEGER})."
            )
        return

    if column.kind == "datetime":
        if kind != "string":
            raise InvalidAnalysisPlanError(
                f"Column '{column.name}' is a date but the filter compares it "
                "with a non-text value. Use an ISO-8601 date string."
            )
        parse_iso_datetime(value)
        return

    if column.kind == "boolean":
        if kind != "boolean":
            raise InvalidAnalysisPlanError(
                f"Column '{column.name}' is boolean but the filter compares it "
                f"with a {kind} value."
            )
        return

    if kind != "string":
        raise InvalidAnalysisPlanError(
            f"Column '{column.name}' is text but the filter compares it with a "
            f"{kind} value."
        )


def _output_info(name: str, kind: ColumnKind) -> ColumnInfo:
    dtype = {
        "numeric": "float64",
        "datetime": "datetime64[ns]",
        "boolean": "boolean",
        "string": "string",
    }[kind]
    return ColumnInfo(name=name, kind=kind, dtype=dtype)


def output_columns_for_plan(
    plan: AnalysisPlan,
    input_columns: Sequence[ColumnInfo],
) -> tuple[ColumnInfo, ...]:
    """Return the exact ordered output schema of one validated plan.

    The engine uses this schema both to validate later pipeline steps before
    execution and to normalise an intermediate result before the next step.
    """

    lookup = _lookup(input_columns)
    names = output_column_names(plan)
    if plan.operation == "missing_values":
        return tuple(
            _output_info(name, kind)
            for name, kind in zip(
                names,
                ("string", "numeric", "numeric", "numeric"),
            )
        )

    if plan.operation in {
        "count_rows",
        "count_distinct",
        "sum",
        "average",
        "median",
        "stddev",
        "variance",
        "percentile",
        "correlation",
    }:
        return (_output_info(names[0], "numeric"),)

    if plan.operation in {"min", "max"}:
        source = lookup[plan.column] if plan.column is not None else None
        kind: ColumnKind = source.kind if source is not None else "numeric"
        return (_output_info(names[0], kind),)

    if plan.operation not in GROUPED_OPERATIONS:
        raise InvalidAnalysisPlanError(
            f"operation '{plan.operation}' has no output schema."
        )

    output: list[ColumnInfo] = []
    for name in plan.group_by:
        output.append(_output_info(name, lookup[name].kind))
    if plan.date_grouping is not None:
        output.append(
            _output_info(
                f"{plan.date_grouping.column}_{plan.date_grouping.granularity}",
                "datetime",
            )
        )
    for aggregation in plan.aggregations:
        if aggregation.function in {"min", "max"}:
            source = (
                lookup[aggregation.column]
                if aggregation.column is not None
                else None
            )
            kind = source.kind if source is not None else "numeric"
        else:
            kind = "numeric"
        output.append(
            _output_info(
                f"{aggregation.function}_{aggregation.column}"
                if not (
                    aggregation.function == "count"
                    and aggregation.column is None
                )
                else "count",
                kind,
            )
        )
    if tuple(item.name for item in output) != names:
        raise InvalidAnalysisPlanError(
            "The analysis output schema could not be derived consistently."
        )
    return tuple(output)
