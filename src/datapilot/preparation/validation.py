"""Dataset-aware validation for preparation plans.

Shape validation lives in :mod:`datapilot.preparation.plan`. This module checks
a plan against one dataset's schema, simulating the schema *after each
operation*, so a later operation is judged against the columns and kinds the
earlier operations actually produced.

The validator accepts :class:`~datapilot.data.profiling.ColumnInfo` values, so a
caller can supply explicit kinds (for example from a future metadata manifest)
instead of relying on dtype inference. That is what will let a derived dataset
keep its types across a CSV round-trip.

Nothing here mutates a frame: the simulation is schema-only. Whether the plan
leaves any rows is decided by execution, which refuses to return an empty
dataset because the ingestion contract cannot store one.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

from pandas.api.types import is_integer_dtype

from datapilot.core.errors import InvalidPreparationPlanError
from datapilot.data.profiling import ColumnInfo
from datapilot.preparation.plan import (
    MAX_TEXT_VALUE_CHARS,
    DropColumnsOperation,
    DropDuplicatesOperation,
    DropMissingOperation,
    FillMissingOperation,
    FilterRowsOperation,
    PreparationOperation,
    PreparationPlan,
    RenameColumnOperation,
    TrimTextOperation,
)

_ORDERED_OPERATORS = frozenset({"gt", "gte", "lt", "lte"})
_NULL_OPERATORS = frozenset({"is_null", "not_null"})
_LIST_OPERATORS = frozenset({"in", "not_in"})

#: Dtypes whose values are plain text. ``classify_column`` reports "string" for
#: a categorical column because it is not numeric, boolean, or datetime, but a
#: categorical stores integer codes over a fixed category set: trimming it can
#: silently change its dtype, and filling it with an unknown category raises
#: inside Pandas. Only these dtypes are trimmed as text.
TEXT_DTYPES = frozenset({"object", "str", "string"})

#: Dtype families that are not text even though ``classify_column`` reports
#: "string" for them, and that a scalar fill would silently upcast to ``object``
#: (for example a timedelta column filled with text). They are matched on the
#: ``str(dtype)`` form that :class:`~datapilot.data.profiling.ColumnInfo` carries,
#: so no dtype object has to be rebuilt from an untrusted string.
_NON_FILLABLE_DTYPE_PREFIXES = ("interval[", "timedelta64[")


def is_non_fillable_dtype(dtype: str) -> bool:
    """Whether a column of this dtype must never be filled with a scalar."""

    return dtype.startswith(_NON_FILLABLE_DTYPE_PREFIXES)


def is_text_column(column: ColumnInfo) -> bool:
    """Whether a column holds plain text values that can be trimmed.

    Execution applies the same test to the live dtype, so a column accepted
    here is one :func:`datapilot.preparation.operations.execute_plan` can trim.
    """

    return column.kind == "string" and column.dtype in TEXT_DTYPES


def _require(
    schema: Sequence[ColumnInfo],
    name: str,
) -> ColumnInfo:
    for column in schema:
        if column.name == name:
            return column
    raise InvalidPreparationPlanError(
        f"Column '{name}' is not present in the dataset."
    )


def _check_value(column: ColumnInfo, value: object) -> None:
    """Require one scalar to match the column's kind exactly."""

    if column.kind == "numeric":
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise InvalidPreparationPlanError(
                f"Column '{column.name}' is numeric but the value is not a number."
            )
        if isinstance(value, float) and not math.isfinite(value):
            raise InvalidPreparationPlanError("Filter and fill values must be finite.")
        return
    if column.kind == "boolean":
        if not isinstance(value, bool):
            raise InvalidPreparationPlanError(
                f"Column '{column.name}' is boolean but the value is not a boolean."
            )
        return
    if column.kind == "string":
        if not isinstance(value, str):
            raise InvalidPreparationPlanError(
                f"Column '{column.name}' is text but the value is not text."
            )
        if len(value) > MAX_TEXT_VALUE_CHARS:
            raise InvalidPreparationPlanError(
                f"Text values must be at most {MAX_TEXT_VALUE_CHARS} characters."
            )
        return
    raise InvalidPreparationPlanError(
        f"Column '{column.name}' has a kind that cannot be compared."
    )


def _check_fill(column: ColumnInfo, value: object) -> None:
    """A fill value must fit the column without silently retyping it."""

    if column.kind == "datetime":
        raise InvalidPreparationPlanError(
            "Filling datetime columns is not supported in preparation plans."
        )
    if is_non_fillable_dtype(column.dtype):
        # Pandas would accept the value and widen the column to object, losing
        # the interval or duration type instead of reporting a mismatch.
        raise InvalidPreparationPlanError(
            f"Column '{column.name}' is stored as {column.dtype} and cannot be "
            "filled with a scalar."
        )
    _check_value(column, value)
    if column.kind == "numeric" and isinstance(value, float):
        # Filling an integer column with a float either raises inside Pandas or
        # silently promotes the dtype. Neither is acceptable here.
        if is_integer_dtype(column.dtype):
            raise InvalidPreparationPlanError(
                f"Column '{column.name}' holds integers and cannot be filled "
                "with a float."
            )


def _check_filter(column: ColumnInfo, operation: FilterRowsOperation) -> None:
    """Validate one comparison against the column's kind."""

    if operation.operator in _NULL_OPERATORS:
        return
    if column.kind == "datetime":
        raise InvalidPreparationPlanError(
            "Datetime comparisons are not supported in preparation plans."
        )
    if operation.operator in _ORDERED_OPERATORS and column.kind != "numeric":
        raise InvalidPreparationPlanError(
            f"Operator '{operation.operator}' has no defined meaning for "
            f"{column.kind} columns."
        )
    if operation.operator in _LIST_OPERATORS:
        for value in operation.values or ():
            _check_value(column, value)
        return
    _check_value(column, operation.value)


def _apply_schema(
    schema: Sequence[ColumnInfo],
    operation: PreparationOperation,
) -> tuple[ColumnInfo, ...]:
    """Validate one operation and return the schema it produces."""

    if isinstance(operation, (DropDuplicatesOperation, DropMissingOperation)):
        for name in operation.columns or ():
            _require(schema, name)
        return tuple(schema)

    if isinstance(operation, FillMissingOperation):
        column = _require(schema, operation.column)
        _check_fill(column, operation.value)
        return tuple(schema)

    if isinstance(operation, TrimTextOperation):
        for name in operation.columns:
            column = _require(schema, name)
            if column.kind != "string":
                raise InvalidPreparationPlanError(
                    f"Column '{name}' is {column.kind} and cannot be trimmed as text."
                )
            if not is_text_column(column):
                raise InvalidPreparationPlanError(
                    f"Column '{name}' is stored as {column.dtype} and cannot be "
                    "trimmed as text."
                )
        return tuple(schema)

    if isinstance(operation, DropColumnsOperation):
        for name in operation.columns:
            _require(schema, name)
        if len(operation.columns) >= len(schema):
            raise InvalidPreparationPlanError(
                "The plan would remove every column from the dataset."
            )
        dropped = set(operation.columns)
        return tuple(column for column in schema if column.name not in dropped)

    if isinstance(operation, RenameColumnOperation):
        column = _require(schema, operation.column)
        if any(item.name == operation.new_name for item in schema):
            raise InvalidPreparationPlanError(
                f"Column '{operation.new_name}' already exists."
            )
        return tuple(
            ColumnInfo(
                name=operation.new_name if item.name == column.name else item.name,
                kind=item.kind,
                dtype=item.dtype,
            )
            for item in schema
        )

    if isinstance(operation, FilterRowsOperation):
        column = _require(schema, operation.column)
        _check_filter(column, operation)
        return tuple(schema)

    raise InvalidPreparationPlanError("Unsupported preparation operation.")


def validate_plan(
    plan: PreparationPlan,
    columns: Sequence[ColumnInfo],
) -> tuple[ColumnInfo, ...]:
    """Validate ``plan`` against ``columns`` and return the final schema.

    Operations are simulated in order, so a rename is visible to later steps
    and a dropped column cannot be referenced afterwards. Raises
    :class:`~datapilot.core.errors.InvalidPreparationPlanError` on the first
    problem; the input schema is never modified.
    """

    if not isinstance(plan, PreparationPlan):
        raise InvalidPreparationPlanError("A preparation plan is required.")
    if not columns:
        raise InvalidPreparationPlanError("The dataset has no columns.")

    schema = tuple(columns)
    names = [column.name for column in schema]
    if len(set(names)) != len(names):
        raise InvalidPreparationPlanError("The dataset schema is ambiguous.")

    for operation in plan.operations:
        schema = _apply_schema(schema, operation)

    if not schema:
        raise InvalidPreparationPlanError(
            "The plan would remove every column from the dataset."
        )
    return schema


__all__ = [
    "TEXT_DTYPES",
    "is_non_fillable_dtype",
    "is_text_column",
    "validate_plan",
]
