"""Deterministic Pandas execution for validated preparation plans.

Execution is deliberately boring: the plan is validated first, the frame is
copied once, and each operation is applied in order. Nothing here evaluates an
expression, builds SQL, or calls user-supplied code. The source frame is never
mutated, and a plan that would produce an empty dataset is rejected after the
copy is made but before anything is returned.

The result carries only counts and column names. Row values are returned as the
new frame itself and never duplicated into execution metadata.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import pandas as pd
from pandas.api.types import is_timedelta64_dtype

from datapilot.core.errors import InvalidPreparationPlanError
from datapilot.data.profiling import ColumnInfo, describe_columns
from datapilot.preparation.plan import (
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
from datapilot.preparation.validation import validate_plan


@dataclass(frozen=True, slots=True)
class OperationEffect:
    """What one operation did, in counts and column names only."""

    kind: str
    rows_before: int
    rows_after: int
    columns_before: tuple[str, ...]
    columns_after: tuple[str, ...]

    @property
    def rows_removed(self) -> int:
        return self.rows_before - self.rows_after

    @property
    def columns_removed(self) -> tuple[str, ...]:
        return tuple(
            name for name in self.columns_before if name not in self.columns_after
        )

    @property
    def columns_added(self) -> tuple[str, ...]:
        return tuple(
            name for name in self.columns_after if name not in self.columns_before
        )


@dataclass(frozen=True, slots=True)
class PreparationResult:
    """A new frame plus the effect of every operation that produced it."""

    frame: pd.DataFrame
    effects: tuple[OperationEffect, ...]

    @property
    def rows_before(self) -> int:
        return self.effects[0].rows_before

    @property
    def rows_after(self) -> int:
        return self.effects[-1].rows_after

    @property
    def columns_before(self) -> tuple[str, ...]:
        return self.effects[0].columns_before

    @property
    def columns_after(self) -> tuple[str, ...]:
        return self.effects[-1].columns_after


def _trim(series: pd.Series) -> pd.Series:
    """Strip text without touching nulls.

    Only plain text columns are trimmed, matching
    :func:`datapilot.preparation.validation.is_text_column`: the nullable string
    dtype keeps its dtype through ``Series.str.strip``, and an object column may
    still hold a non-text value, which is passed through unchanged rather than
    becoming null. Any other dtype (notably ``category``) is refused instead of
    being mapped silently, which would quietly retype the column.
    """

    if isinstance(series.dtype, pd.StringDtype):
        return series.str.strip()
    if series.dtype == object:
        return series.map(
            lambda value: value.strip() if isinstance(value, str) else value
        )
    raise InvalidPreparationPlanError(
        f"A {series.dtype} column cannot be trimmed as text."
    )


def _fill_missing(frame: pd.DataFrame, operation: FillMissingOperation) -> pd.DataFrame:
    """Fill one column, keeping every failure inside the domain error type.

    A categorical column can only take a value that is already a category.
    Pandas raises ``TypeError`` or ``ValueError`` for any other value, so that
    case is refused explicitly and any residual Pandas error is translated:
    a caller must never see a raw library exception for an unsupported plan.
    """

    series = frame[operation.column]
    if isinstance(series.dtype, pd.IntervalDtype) or is_timedelta64_dtype(
        series.dtype
    ):
        # Pandas accepts the fill and widens the column to object, so the type
        # would be lost silently. Validation refuses this too; this guard keeps
        # the refusal true even when a caller supplies its own column schema.
        raise InvalidPreparationPlanError(
            f"Column '{operation.column}' is stored as {series.dtype} and cannot "
            "be filled with a scalar."
        )
    if isinstance(series.dtype, pd.CategoricalDtype):
        if operation.value not in series.cat.categories:
            raise InvalidPreparationPlanError(
                f"Column '{operation.column}' is categorical and does not "
                "contain the fill value as a category."
            )
    try:
        frame[operation.column] = series.fillna(operation.value)
    except (TypeError, ValueError):
        raise InvalidPreparationPlanError(
            f"Column '{operation.column}' cannot be filled with the given value."
        ) from None
    return frame


def _filter_mask(series: pd.Series, operation: FilterRowsOperation) -> pd.Series:
    """Build a boolean mask with explicit SQL-like null semantics.

    ``eq``, the ordering operators, ``in`` and ``not_in`` never match a null;
    ``ne`` matches nulls (``IS DISTINCT FROM``), matching the analysis engine's
    documented filter behaviour.
    """

    operator = operation.operator
    if operator == "is_null":
        return series.isna()
    if operator == "not_null":
        return series.notna()
    if operator == "in":
        return series.isin(operation.values)
    if operator == "not_in":
        return ~series.isin(operation.values) & series.notna()

    value = operation.value
    if operator == "eq":
        mask = series == value
    elif operator == "ne":
        mask = (series != value) | series.isna()
    elif operator == "gt":
        mask = series > value
    elif operator == "gte":
        mask = series >= value
    elif operator == "lt":
        mask = series < value
    elif operator == "lte":
        mask = series <= value
    else:  # pragma: no cover - the schema is a closed set
        raise InvalidPreparationPlanError(
            f"Unsupported filter operator '{operator}'."
        )
    return mask.fillna(False).astype(bool)


def _apply(frame: pd.DataFrame, operation: PreparationOperation) -> pd.DataFrame:
    """Apply one validated operation to the working copy."""

    if isinstance(operation, DropDuplicatesOperation):
        return frame.drop_duplicates(subset=operation.columns, keep="first")

    if isinstance(operation, DropMissingOperation):
        return frame.dropna(how=operation.how, subset=operation.columns)

    if isinstance(operation, FillMissingOperation):
        return _fill_missing(frame, operation)

    if isinstance(operation, TrimTextOperation):
        for name in operation.columns:
            frame[name] = _trim(frame[name])
        return frame

    if isinstance(operation, DropColumnsOperation):
        return frame.drop(columns=list(operation.columns))

    if isinstance(operation, RenameColumnOperation):
        return frame.rename(columns={operation.column: operation.new_name})

    if isinstance(operation, FilterRowsOperation):
        return frame.loc[_filter_mask(frame[operation.column], operation)]

    raise InvalidPreparationPlanError("Unsupported preparation operation.")


def execute_plan(
    frame: pd.DataFrame,
    plan: PreparationPlan,
    *,
    columns: Sequence[ColumnInfo] | None = None,
) -> PreparationResult:
    """Validate ``plan`` and return a new frame with its effects.

    ``columns`` may be supplied to override inferred kinds (for example from a
    future metadata manifest). Validation runs before the copy, so an invalid
    plan cannot touch the data. The returned frame keeps the original index
    labels; no index column is added or reset.
    """

    if not isinstance(frame, pd.DataFrame):
        raise TypeError("frame must be a pandas DataFrame")
    schema = tuple(columns) if columns is not None else describe_columns(frame)
    validate_plan(plan, schema)

    working = frame.copy()
    effects: list[OperationEffect] = []
    for operation in plan.operations:
        before_rows = int(len(working.index))
        before_columns = tuple(str(name) for name in working.columns)
        working = _apply(working, operation)
        effects.append(
            OperationEffect(
                kind=operation.kind,
                rows_before=before_rows,
                rows_after=int(len(working.index)),
                columns_before=before_columns,
                columns_after=tuple(str(name) for name in working.columns),
            )
        )

    if working.shape[1] == 0:
        raise InvalidPreparationPlanError(
            "The plan would remove every column from the dataset."
        )
    if len(working.index) == 0:
        # The ingestion contract rejects empty datasets, so a derived dataset
        # with no rows could never be stored or reloaded.
        raise InvalidPreparationPlanError(
            "The plan would remove every row from the dataset."
        )
    return PreparationResult(frame=working, effects=tuple(effects))


__all__ = ["OperationEffect", "PreparationResult", "execute_plan"]
