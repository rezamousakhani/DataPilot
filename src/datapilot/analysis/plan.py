"""Strict analysis-plan schema: the only query vocabulary the engine accepts.

An analysis plan is a declarative description of one deterministic calculation.
It is deliberately *not* a query language: there is no expression tree, no raw
SQL, no function names chosen by the caller, and no free-form predicate. Every
field is a closed enum or a column reference, so a plan produced by a language
model can be validated without trusting it.

Validation happens in two layers:

1. This module validates shape and internal consistency (which fields are
   required for which operation, value arity, list sizes, numeric bounds).
2. :func:`datapilot.analysis.validation.validate_plan` validates the plan
   against a specific dataset: column existence, column kind, and filter/value
   type compatibility.
"""

from __future__ import annotations

import math
from typing import Annotated, Literal, Sequence, TypeAlias

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, model_validator

ScalarValue: TypeAlias = str | int | float | bool | None

#: Column names are matched exactly against the dataset allowlist. The pattern
#: only rejects control characters so that log lines and SQL identifiers stay
#: well-formed; it is not a substitute for the allowlist check.
ColumnName = Annotated[
    str,
    StringConstraints(min_length=1, max_length=128, pattern=r"^[^\x00-\x1f\x7f]+$"),
]

AnalysisOperation: TypeAlias = Literal[
    "count_rows",
    "count_distinct",
    "sum",
    "average",
    "median",
    "stddev",
    "variance",
    "percentile",
    "correlation",
    "min",
    "max",
    "group_by",
    "top_n",
    "missing_values",
]

AggregationFunction: TypeAlias = Literal[
    "count",
    "count_distinct",
    "sum",
    "average",
    "median",
    "min",
    "max",
]

FilterOperator: TypeAlias = Literal[
    "eq",
    "ne",
    "gt",
    "gte",
    "lt",
    "lte",
    "is_null",
    "is_not_null",
    "in",
    "not_in",
    "contains",
    "starts_with",
    "between",
]

DateGranularity: TypeAlias = Literal["day", "week", "month", "quarter", "year"]
SortDirection: TypeAlias = Literal["asc", "desc"]

MAX_GROUP_COLUMNS = 3
MAX_AGGREGATIONS = 8
MAX_FILTERS = 10
MAX_SORT_COLUMNS = 3
MAX_FILTER_LIST_VALUES = 50
MAX_RESULT_ROWS = 1_000
DEFAULT_RESULT_ROWS = 100
MAX_PIPELINE_STEPS = 8

#: Largest integer magnitude accepted in a filter.
#:
#: DuckDB binds Python integers losslessly as BIGINT, UBIGINT, HUGEINT or
#: UHUGEINT, but a DOUBLE column converts the bound integer to IEEE-754
#: binary64 for the comparison. Binary64 represents every integer up to 2**53
#: exactly; 2**53 + 1 already compares equal to a DOUBLE column holding 2**53
#: (verified against DuckDB 2.0.1). The same holds on the negative side.
#: Numeric columns share one ``numeric`` kind regardless of their pandas dtype,
#: so the boundary must be the one that is safe for *all* of them.
MAX_SAFE_FILTER_INTEGER = 2**53

#: Operations that return exactly one row from a whole (filtered) dataset.
SINGLE_VALUE_OPERATIONS: frozenset[str] = frozenset(
    {
        "count_rows",
        "count_distinct",
        "sum",
        "average",
        "median",
        "stddev",
        "variance",
        "percentile",
        "correlation",
        "min",
        "max",
    }
)
#: Single-value operations that must name a metric column.
COLUMN_REQUIRED_OPERATIONS: frozenset[str] = frozenset(
    {
        "count_distinct",
        "sum",
        "average",
        "median",
        "stddev",
        "variance",
        "percentile",
        "correlation",
        "min",
        "max",
    }
)
#: Operations that accept the sample/population switch.
SAMPLE_SWITCH_OPERATIONS: frozenset[str] = frozenset({"stddev", "variance"})
#: Operations that aggregate per group.
GROUPED_OPERATIONS: frozenset[str] = frozenset({"group_by", "top_n"})

_NULL_OPERATORS = frozenset({"is_null", "is_not_null"})
_LIST_OPERATORS = frozenset({"in", "not_in"})
_RANGE_OPERATORS = frozenset({"gt", "gte", "lt", "lte"})
_TEXT_OPERATORS = frozenset({"contains", "starts_with"})


def scalar_kind(value: ScalarValue) -> str:
    """Classify a filter value into a coarse comparison kind."""

    if value is None:
        return "null"
    if isinstance(value, bool):
        return "boolean"
    if isinstance(value, (int, float)):
        return "number"
    return "string"


def is_finite_number(value: object) -> bool:
    """Return True when ``value`` is a finite number (booleans excluded).

    This checks finiteness only. Python integers are always finite no matter
    how large; the separate :func:`is_supported_integer` check enforces the
    magnitude that can still be compared exactly.
    """

    if isinstance(value, bool):
        return False
    if isinstance(value, int):
        # Python integers are always finite; float() would overflow on huge ints.
        return True
    if isinstance(value, float):
        return math.isfinite(value)
    return False


def is_supported_integer(value: object) -> bool:
    """True for non-boolean ints whose magnitude compares exactly as a double."""

    if isinstance(value, bool) or not isinstance(value, int):
        return False
    return -MAX_SAFE_FILTER_INTEGER <= value <= MAX_SAFE_FILTER_INTEGER


def _require_finite(values: Sequence[ScalarValue], operator: str) -> None:
    """Reject NaN and infinities, which have no meaningful filter semantics."""

    for item in values:
        if isinstance(item, float) and not math.isfinite(item):
            raise ValueError(
                f"operator '{operator}' requires finite numeric values; "
                "NaN and infinity are not supported"
            )


def _require_supported_integers(values: Sequence[ScalarValue], operator: str) -> None:
    """Reject integers too large to compare exactly against a DOUBLE column.

    Booleans are excluded explicitly: they are a distinct scalar kind here and
    must keep their own operator rules rather than being treated as integers.
    """

    for item in values:
        if isinstance(item, bool) or not isinstance(item, int):
            continue
        if not is_supported_integer(item):
            raise ValueError(
                f"operator '{operator}' requires integers within "
                f"+/- {MAX_SAFE_FILTER_INTEGER}"
            )


class Filter(BaseModel):
    """One allowlisted predicate. Values are bound as query parameters.

    The model is strict: values are never coerced between ``str``, ``int``,
    ``float`` and ``bool``. A caller that sends ``"5"`` for a numeric column is
    rejected rather than silently compared as text.
    """

    model_config = ConfigDict(extra="forbid", strict=True)

    column: ColumnName
    operator: FilterOperator
    value: ScalarValue | list[ScalarValue] = None

    @model_validator(mode="after")
    def check_value_shape(self) -> Filter:
        operator = self.operator
        value = self.value

        if operator in _NULL_OPERATORS:
            if value is not None:
                raise ValueError(f"operator '{operator}' does not accept a value")
            return self

        if value is None:
            raise ValueError(f"operator '{operator}' requires a value")

        if operator in _LIST_OPERATORS:
            if not isinstance(value, list):
                raise ValueError(f"operator '{operator}' requires a list of values")
            if not value:
                raise ValueError(f"operator '{operator}' requires at least one value")
            if len(value) > MAX_FILTER_LIST_VALUES:
                raise ValueError(
                    f"operator '{operator}' accepts at most "
                    f"{MAX_FILTER_LIST_VALUES} values"
                )
            if any(item is None for item in value):
                raise ValueError(f"operator '{operator}' does not accept null values")
            if len({scalar_kind(item) for item in value}) > 1:
                raise ValueError(f"operator '{operator}' requires values of one kind")
            _require_finite(value, operator)
            _require_supported_integers(value, operator)
            return self

        if operator == "between":
            if not isinstance(value, list):
                raise ValueError("operator 'between' requires two values")
            if len(value) != 2:
                raise ValueError("operator 'between' requires exactly two values")
            if any(item is None for item in value):
                raise ValueError("operator 'between' does not accept null values")
            if len({scalar_kind(item) for item in value}) > 1:
                raise ValueError("operator 'between' requires values of one kind")
            _require_finite(value, operator)
            _require_supported_integers(value, operator)
            return self

        if isinstance(value, list):
            raise ValueError(f"operator '{operator}' accepts a single value")

        _require_finite([value], operator)
        _require_supported_integers([value], operator)

        if operator in _TEXT_OPERATORS and not isinstance(value, str):
            raise ValueError(f"operator '{operator}' requires a text value")

        if operator in _RANGE_OPERATORS and isinstance(value, bool):
            raise ValueError(f"operator '{operator}' does not accept a boolean")

        return self


class Aggregation(BaseModel):
    """One allowlisted aggregate expression used by grouped operations."""

    model_config = ConfigDict(extra="forbid", strict=True)

    function: AggregationFunction
    column: ColumnName | None = None

    @model_validator(mode="after")
    def check_column_requirement(self) -> Aggregation:
        if self.function == "count":
            # COUNT(*) when no column is given, COUNT(column) otherwise.
            return self
        if self.column is None:
            raise ValueError(f"aggregation '{self.function}' requires a column")
        return self


class DateGrouping(BaseModel):
    """Truncate one date column to a calendar bucket before grouping."""

    model_config = ConfigDict(extra="forbid", strict=True)

    column: ColumnName
    granularity: DateGranularity = "month"


class SortSpec(BaseModel):
    """Order the result by a produced output column."""

    model_config = ConfigDict(extra="forbid", strict=True)

    column: ColumnName
    direction: SortDirection = "asc"


class AnalysisPlan(BaseModel):
    """A complete, validated description of one deterministic calculation."""

    model_config = ConfigDict(extra="forbid", strict=True)

    operation: AnalysisOperation
    column: ColumnName | None = None
    second_column: ColumnName | None = None
    sample: bool | None = None
    percentile: float | None = None
    aggregations: list[Aggregation] = Field(
        default_factory=list, max_length=MAX_AGGREGATIONS
    )
    group_by: list[ColumnName] = Field(default_factory=list, max_length=MAX_GROUP_COLUMNS)
    date_grouping: DateGrouping | None = None
    filters: list[Filter] = Field(default_factory=list, max_length=MAX_FILTERS)
    sort: list[SortSpec] = Field(default_factory=list, max_length=MAX_SORT_COLUMNS)
    limit: int = Field(default=DEFAULT_RESULT_ROWS, ge=1, le=MAX_RESULT_ROWS)

    @model_validator(mode="after")
    def check_operation_shape(self) -> AnalysisPlan:
        if (
            self.operation not in SAMPLE_SWITCH_OPERATIONS
            and self.sample is not None
        ):
            raise ValueError(
                f"operation '{self.operation}' does not accept a sample switch"
            )

        if self.operation == "percentile":
            if self.percentile is None:
                raise ValueError("operation 'percentile' requires a percentile")
            if not math.isfinite(self.percentile) or not 0.0 <= self.percentile <= 100.0:
                raise ValueError("percentile must be a finite number from 0 to 100")
            if self.second_column is not None:
                raise ValueError("operation 'percentile' does not accept second_column")
        else:
            if self.percentile is not None:
                raise ValueError(
                    f"operation '{self.operation}' does not accept a percentile"
                )
            if self.operation == "correlation":
                if self.second_column is None:
                    raise ValueError("operation 'correlation' requires second_column")
                if self.second_column == self.column:
                    raise ValueError(
                        "operation 'correlation' requires two different columns"
                    )
            elif self.second_column is not None:
                raise ValueError(
                    f"operation '{self.operation}' does not accept second_column"
                )

        if len(set(self.group_by)) != len(self.group_by):
            raise ValueError("group_by must not repeat a column")

        sort_columns = [spec.column for spec in self.sort]
        if len(set(sort_columns)) != len(sort_columns):
            raise ValueError("sort must not repeat a column")

        if (
            self.date_grouping is not None
            and self.date_grouping.column in self.group_by
        ):
            raise ValueError(
                "a column cannot appear in both group_by and date_grouping"
            )

        if self.operation in GROUPED_OPERATIONS:
            self._check_grouped_shape()
        elif self.operation == "missing_values":
            self._check_missing_values_shape()
        else:
            self._check_single_value_shape()

        return self

    def _check_grouped_shape(self) -> None:
        if self.column is not None:
            raise ValueError(
                f"operation '{self.operation}' does not accept a top-level column"
            )
        if not self.aggregations:
            raise ValueError(f"operation '{self.operation}' requires aggregations")
        if not self.group_by and self.date_grouping is None:
            raise ValueError(
                f"operation '{self.operation}' requires group_by or date_grouping"
            )

    def _check_missing_values_shape(self) -> None:
        if self.aggregations:
            raise ValueError("operation 'missing_values' does not accept aggregations")
        if self.group_by:
            raise ValueError("operation 'missing_values' does not accept group_by")
        if self.date_grouping is not None:
            raise ValueError(
                "operation 'missing_values' does not accept date_grouping"
            )
        if self.sort:
            raise ValueError("operation 'missing_values' does not accept sort")

    def _check_single_value_shape(self) -> None:
        if self.operation in COLUMN_REQUIRED_OPERATIONS:
            if self.column is None:
                raise ValueError(f"operation '{self.operation}' requires a column")
        elif self.column is not None:
            raise ValueError(
                f"operation '{self.operation}' does not accept a column"
            )

        if self.aggregations:
            raise ValueError(
                f"operation '{self.operation}' does not accept aggregations"
            )
        if self.group_by:
            raise ValueError(f"operation '{self.operation}' does not accept group_by")
        if self.date_grouping is not None:
            raise ValueError(
                f"operation '{self.operation}' does not accept date_grouping"
            )
        if self.sort:
            raise ValueError(f"operation '{self.operation}' does not accept sort")


def aggregation_alias(
    function: str,
    column: str | None,
    second_column: str | None = None,
) -> str:
    """Return the deterministic output name for one aggregate or statistic."""

    if function == "count" and column is None:
        return "count"
    if function == "correlation":
        return f"correlation_{column}_{second_column}"
    return f"{function}_{column}"


def date_grouping_alias(grouping: DateGrouping) -> str:
    """Return the deterministic output name for a truncated date bucket."""

    return f"{grouping.column}_{grouping.granularity}"


def output_column_names(plan: AnalysisPlan) -> tuple[str, ...]:
    """Return the ordered result columns a plan will produce."""

    if plan.operation == "missing_values":
        return ("column", "missing_count", "missing_percentage", "total_rows")
    if plan.operation == "count_rows":
        return ("row_count",)
    if plan.operation in SINGLE_VALUE_OPERATIONS:
        return (
            aggregation_alias(
                plan.operation, plan.column, plan.second_column
            ),
        )

    names: list[str] = list(plan.group_by)
    if plan.date_grouping is not None:
        names.append(date_grouping_alias(plan.date_grouping))
    names.extend(
        aggregation_alias(aggregation.function, aggregation.column)
        for aggregation in plan.aggregations
    )
    return tuple(names)
